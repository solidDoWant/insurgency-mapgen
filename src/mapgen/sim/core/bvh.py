"""Pure-JAX stackless linear BVH for exact 3D eye-to-eye segment occlusion.

Builds a compact, DFS-threaded bounding volume hierarchy (BVH) once on the host from
a map's sight-blocking triangle mesh and traces batched 3D line segments with
Moller-Trumbore triangle intersection, immediate skip for masked-out pairs, and
immediate early exit on first hit.

On GPU backends with Pallas-Triton available (and JIT enabled), dispatches to a single
fused Pallas-Triton kernel (one program per block of ``PALLAS_BLOCK_SIZE`` rays) that
runs the entire stackless BVH traversal in registers with masked node/leaf loads and
per-block early exit. On CPU or under ``jax.disable_jit()``, falls back to an exact
pure-JAX ``jax.lax.while_loop`` implementation.

All device leaves are strictly ``float32`` / ``int32`` with zero 64-bit arithmetic,
zero host callbacks, and zero nested ``jax.jit`` calls. This module performs no JAX
array allocation at import time.
"""

from __future__ import annotations

import importlib
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.experimental import pallas as pl

from mapgen.sim.core.rays_pallas import pallas_triton_available

# Triangles stored per BVH leaf (padded with degenerate zero-area triangles for branchless tests).
LEAF_SIZE: Final[int] = 4
# Rays processed per Pallas-Triton program (one warp = 32 lanes for zero cross-warp sync).
PALLAS_BLOCK_SIZE: Final[int] = 32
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
    neg_bary_eps = jnp.float32(-_BARY_EPS)
    one_plus_bary_eps = jnp.float32(1.0 + _BARY_EPS)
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
        & (u >= neg_bary_eps)
        & (v >= neg_bary_eps)
        & (u + v <= one_plus_bary_eps)
        & (t >= zero)
        & (t < t_maxs[:, None])
    )
    return jnp.any(tri_hit, axis=-1)


def _any_lane_triton(mask: jax.Array) -> jax.Array:
    """Triton-safe reduction equivalent to ``jnp.any(mask)`` using ``reduce_max``."""
    return jnp.max(mask.astype(jnp.int32)) > jnp.int32(0)


def _pallas_load_tri_hit(
    leaf_refs: tuple[Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    tmax: jax.Array,
    load_fn: Any,
) -> jax.Array:
    """Test ``LEAF_SIZE`` triangles per lane in registers with masked global loads."""
    v0_ref, e1_ref, e2_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    neg_bary_eps = jnp.float32(-_BARY_EPS)
    one_plus_bary_eps = jnp.float32(1.0 + _BARY_EPS)
    det_eps = jnp.float32(_DET_EPS)
    hit_any = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    for k in range(LEAF_SIZE):
        lane_mask = test_leaf & (~hit_any)
        v0x = load_fn(v0_ref.at[safe_lidx, k, 0], mask=lane_mask, other=zero)
        v0y = load_fn(v0_ref.at[safe_lidx, k, 1], mask=lane_mask, other=zero)
        v0z = load_fn(v0_ref.at[safe_lidx, k, 2], mask=lane_mask, other=zero)
        e1x = load_fn(e1_ref.at[safe_lidx, k, 0], mask=lane_mask, other=zero)
        e1y = load_fn(e1_ref.at[safe_lidx, k, 1], mask=lane_mask, other=zero)
        e1z = load_fn(e1_ref.at[safe_lidx, k, 2], mask=lane_mask, other=zero)
        e2x = load_fn(e2_ref.at[safe_lidx, k, 0], mask=lane_mask, other=zero)
        e2y = load_fn(e2_ref.at[safe_lidx, k, 1], mask=lane_mask, other=zero)
        e2z = load_fn(e2_ref.at[safe_lidx, k, 2], mask=lane_mask, other=zero)

        px = dy * e2z - dz * e2y
        py = dz * e2x - dx * e2z
        pz = dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        valid_det = jnp.abs(det) > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)

        tx = ox - v0x
        ty = oy - v0y
        tz = oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det

        qx = ty * e1z - tz * e1y
        qy = tz * e1x - tx * e1z
        qz = tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det

        tri_hit = (
            lane_mask
            & valid_det
            & (u >= neg_bary_eps)
            & (v >= neg_bary_eps)
            & (u + v <= one_plus_bary_eps)
            & (t >= zero)
            & (t < tmax)
        )
        hit_any = hit_any | tri_hit
    return hit_any


def _pallas_slab_hit(
    bmin_ref: Any,
    bmax_ref: Any,
    safe_node: jax.Array,
    active: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_inv_dir: tuple[jax.Array, jax.Array, jax.Array],
    tmax: jax.Array,
    load_fn: Any,
) -> jax.Array:
    """Masked slab AABB test for ``PALLAS_BLOCK_SIZE`` rays in registers."""
    ox, oy, oz = ray_orig
    idx, idy, idz = ray_inv_dir
    zero = jnp.float32(0.0)
    bmin_x = load_fn(bmin_ref.at[safe_node, 0], mask=active, other=zero)
    bmin_y = load_fn(bmin_ref.at[safe_node, 1], mask=active, other=zero)
    bmin_z = load_fn(bmin_ref.at[safe_node, 2], mask=active, other=zero)
    bmax_x = load_fn(bmax_ref.at[safe_node, 0], mask=active, other=zero)
    bmax_y = load_fn(bmax_ref.at[safe_node, 1], mask=active, other=zero)
    bmax_z = load_fn(bmax_ref.at[safe_node, 2], mask=active, other=zero)

    tx0 = (bmin_x - ox) * idx
    tx1 = (bmax_x - ox) * idx
    ty0 = (bmin_y - oy) * idy
    ty1 = (bmax_y - oy) * idy
    tz0 = (bmin_z - oz) * idz
    tz1 = (bmax_z - oz) * idz

    t_lo = jnp.maximum(jnp.maximum(jnp.minimum(tx0, tx1), jnp.minimum(ty0, ty1)), jnp.minimum(tz0, tz1))
    t_hi = jnp.minimum(jnp.minimum(jnp.maximum(tx0, tx1), jnp.maximum(ty0, ty1)), jnp.maximum(tz0, tz1))
    return active & (t_hi >= jnp.maximum(t_lo, zero)) & (t_lo <= tmax)


def _pallas_rays_from_endpoints(
    bvh_origin_ref: Any,
    p0: tuple[jax.Array, jax.Array, jax.Array],
    p1: tuple[jax.Array, jax.Array, jax.Array],
    active_init: jax.Array,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    jax.Array,
    jax.Array,
]:
    """Derive recentered ray origin, dir, inv_dir, tmax, and active mask from endpoint tuples."""
    p0x, p0y, p0z = p0
    p1x, p1y, p1z = p1
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    eps = jnp.float32(RAY_EPSILON)
    eps2 = jnp.float32(2.0 * RAY_EPSILON)
    inv_dir_eps = jnp.float32(1.0 / _INV_DIR_MAX)
    pos_inv_dir_max = jnp.float32(_INV_DIR_MAX)
    neg_inv_dir_max = jnp.float32(-_INV_DIR_MAX)

    delx, dely, delz = p1x - p0x, p1y - p0y, p1z - p0z
    length = jnp.sqrt(delx * delx + dely * dely + delz * delz)
    has_len = length > eps2
    active_ray = active_init & has_len
    safe_len = jnp.where(has_len, length, one)
    dx, dy, dz = delx / safe_len, dely / safe_len, delz / safe_len

    ox = (p0x - bvh_origin_ref[0]) + dx * eps
    oy = (p0y - bvh_origin_ref[1]) + dy * eps
    oz = (p0z - bvh_origin_ref[2]) + dz * eps
    tmax = jnp.maximum(length - eps2, zero)

    nz_x, nz_y, nz_z = jnp.abs(dx) > inv_dir_eps, jnp.abs(dy) > inv_dir_eps, jnp.abs(dz) > inv_dir_eps
    idx = jnp.where(nz_x, one / jnp.where(nz_x, dx, one), jnp.where(dx >= zero, pos_inv_dir_max, neg_inv_dir_max))
    idy = jnp.where(nz_y, one / jnp.where(nz_y, dy, one), jnp.where(dy >= zero, pos_inv_dir_max, neg_inv_dir_max))
    idz = jnp.where(nz_z, one / jnp.where(nz_z, dz, one), jnp.where(dz >= zero, pos_inv_dir_max, neg_inv_dir_max))
    return (ox, oy, oz), (dx, dy, dz), (idx, idy, idz), tmax, active_ray


def _pallas_load_segment_rays(
    bvh_origin_ref: Any,
    p0_ref: Any,
    p1_ref: Any,
    *,
    safe_ray: jax.Array,
    active_init: jax.Array,
    load_fn: Any,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    jax.Array,
    jax.Array,
]:
    """Load masked segment endpoints and derive recentered ray origin, dir, inv_dir, tmax, and active mask."""
    zero = jnp.float32(0.0)
    p0x = load_fn(p0_ref.at[safe_ray, 0], mask=active_init, other=zero)
    p0y = load_fn(p0_ref.at[safe_ray, 1], mask=active_init, other=zero)
    p0z = load_fn(p0_ref.at[safe_ray, 2], mask=active_init, other=zero)
    p1x = load_fn(p1_ref.at[safe_ray, 0], mask=active_init, other=zero)
    p1y = load_fn(p1_ref.at[safe_ray, 1], mask=active_init, other=zero)
    p1z = load_fn(p1_ref.at[safe_ray, 2], mask=active_init, other=zero)
    return _pallas_rays_from_endpoints(bvh_origin_ref, (p0x, p0y, p0z), (p1x, p1y, p1z), active_init)


def _pallas_traverse_bvh_blocked(
    bmin_ref: Any,
    bmax_ref: Any,
    miss_next_ref: Any,
    leaf_idx_ref: Any,
    leaf_refs: tuple[Any, Any, Any],
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    ray_inv_dir: tuple[jax.Array, jax.Array, jax.Array],
    tmax: jax.Array,
    active_ray: jax.Array,
    num_nodes: int,
    load_fn: Any,
) -> jax.Array:
    """Stackless BVH any-hit traversal over ``PALLAS_BLOCK_SIZE`` rays in registers."""
    max_steps = jnp.int32(num_nodes)
    init_node = jnp.where(active_ray, jnp.int32(0), jnp.int32(-1))
    init_hit = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    def cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        node, hit, step = state
        return _any_lane_triton((node >= jnp.int32(0)) & (~hit)) & (step < max_steps)

    def body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        node, hit, step = state
        active = (node >= jnp.int32(0)) & (~hit)
        safe_node = jnp.maximum(node, jnp.int32(0))
        aabb_hit = _pallas_slab_hit(
            bmin_ref,
            bmax_ref,
            safe_node,
            active,
            ray_orig=ray_orig,
            ray_inv_dir=ray_inv_dir,
            tmax=tmax,
            load_fn=load_fn,
        )
        lidx = load_fn(leaf_idx_ref.at[safe_node], mask=aabb_hit, other=jnp.int32(-1))
        is_leaf = lidx >= jnp.int32(0)
        need_mnext = active & ((~aabb_hit) | is_leaf)
        mnext = load_fn(miss_next_ref.at[safe_node], mask=need_mnext, other=jnp.int32(-1))
        test_leaf = aabb_hit & is_leaf
        leaf_hit = jax.lax.cond(
            _any_lane_triton(test_leaf),
            lambda: _pallas_load_tri_hit(
                leaf_refs,
                jnp.maximum(lidx, jnp.int32(0)),
                test_leaf,
                ray_orig=ray_orig,
                ray_dir=ray_dir,
                tmax=tmax,
                load_fn=load_fn,
            ),
            lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        next_node = jnp.where(
            (~active) | leaf_hit,
            jnp.int32(-1),
            jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext),
        )
        return next_node, hit | leaf_hit, step + jnp.int32(1)

    _, final_hit, _ = jax.lax.while_loop(cond, body, (init_node, init_hit, jnp.int32(0)))
    return final_hit


def _make_bvh_pallas_kernel(num_rays: int, num_nodes: int) -> Any:
    """Build the fused Pallas-Triton BVH traversal kernel for static ``(num_rays, num_nodes)``."""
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
        bvh_origin_ref: Any,
        p0_ref: Any,
        p1_ref: Any,
        active_mask_ref: Any,
        out_hit_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        ray_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = ray_idx < jnp.int32(num_rays)
        safe_ray = jnp.minimum(ray_idx, jnp.int32(num_rays - 1))

        run_u8 = load_fn(active_mask_ref.at[safe_ray], mask=in_bounds, other=jnp.uint8(0))
        active_init = in_bounds & (run_u8 != jnp.uint8(0))

        def _trace_block() -> jax.Array:
            ray_orig, ray_dir, ray_inv_dir, tmax, active_ray = _pallas_load_segment_rays(
                bvh_origin_ref,
                p0_ref,
                p1_ref,
                safe_ray=safe_ray,
                active_init=active_init,
                load_fn=load_fn,
            )
            return _pallas_traverse_bvh_blocked(
                bmin_ref,
                bmax_ref,
                miss_next_ref,
                leaf_idx_ref,
                (leaf_v0_ref, leaf_e1_ref, leaf_e2_ref),
                ray_orig=ray_orig,
                ray_dir=ray_dir,
                ray_inv_dir=ray_inv_dir,
                tmax=tmax,
                active_ray=active_ray,
                num_nodes=num_nodes,
                load_fn=load_fn,
            )

        final_hit = jax.lax.cond(
            _any_lane_triton(active_init),
            _trace_block,
            lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        store_fn(out_hit_ref.at[ray_idx], final_hit.astype(jnp.uint8))

    return kernel


def _make_bvh_indexed_pairs_pallas_kernel(
    total_pairs: int,
    num_nodes: int,
    num_agents: int,
    num_tri: int,
) -> Any:
    """Build Pallas-Triton BVH traversal kernel reading eyes directly via compacted pair indices."""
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
        bvh_origin_ref: Any,
        eyes_ref: Any,
        tri_i_ref: Any,
        tri_j_ref: Any,
        packed_pair_idx_ref: Any,
        out_hit_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        ray_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = ray_idx < jnp.int32(total_pairs)
        safe_ray = jnp.minimum(ray_idx, jnp.int32(total_pairs - 1))

        pair_idx = load_fn(packed_pair_idx_ref.at[safe_ray], mask=in_bounds, other=jnp.int32(-1))
        active_init = in_bounds & (pair_idx >= jnp.int32(0))

        def _trace_block() -> jax.Array:
            zero = jnp.float32(0.0)
            safe_pair = jnp.maximum(pair_idx, jnp.int32(0))
            num_t = jnp.int32(num_tri)
            b_idx = safe_pair // num_t
            t_idx = safe_pair - b_idx * num_t
            ai = load_fn(tri_i_ref.at[t_idx], mask=active_init, other=jnp.int32(0))
            aj = load_fn(tri_j_ref.at[t_idx], mask=active_init, other=jnp.int32(0))
            base_b = b_idx * jnp.int32(num_agents)
            i_flat, j_flat = base_b + ai, base_b + aj

            p0x = load_fn(eyes_ref.at[i_flat, 0], mask=active_init, other=zero)
            p0y = load_fn(eyes_ref.at[i_flat, 1], mask=active_init, other=zero)
            p0z = load_fn(eyes_ref.at[i_flat, 2], mask=active_init, other=zero)
            p1x = load_fn(eyes_ref.at[j_flat, 0], mask=active_init, other=zero)
            p1y = load_fn(eyes_ref.at[j_flat, 1], mask=active_init, other=zero)
            p1z = load_fn(eyes_ref.at[j_flat, 2], mask=active_init, other=zero)
            ray_orig, ray_dir, ray_inv_dir, tmax, active_ray = _pallas_rays_from_endpoints(
                bvh_origin_ref,
                (p0x, p0y, p0z),
                (p1x, p1y, p1z),
                active_init,
            )
            return _pallas_traverse_bvh_blocked(
                bmin_ref,
                bmax_ref,
                miss_next_ref,
                leaf_idx_ref,
                (leaf_v0_ref, leaf_e1_ref, leaf_e2_ref),
                ray_orig=ray_orig,
                ray_dir=ray_dir,
                ray_inv_dir=ray_inv_dir,
                tmax=tmax,
                active_ray=active_ray,
                num_nodes=num_nodes,
                load_fn=load_fn,
            )

        final_hit = jax.lax.cond(
            _any_lane_triton(active_init),
            _trace_block,
            lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        store_fn(out_hit_ref.at[ray_idx], final_hit.astype(jnp.uint8))

    return kernel


def _bvh_indexed_pairs_pallas_launch(
    bvh: SightBVH,
    eyes_flat: jax.Array,
    tri_i: jax.Array,
    tri_j: jax.Array,
    packed_pair_idx: jax.Array,
    *,
    num_agents: int,
    interpret: bool = False,
) -> jax.Array:
    """Launch indexed-pair Pallas-Triton BVH traversal over ``packed_pair_idx``."""
    total_pairs = int(packed_pair_idx.shape[0])
    num_nodes = int(bvh.bmin.shape[0])
    num_tri = int(tri_i.shape[0])
    num_blocks = (total_pairs + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_pairs = num_blocks * PALLAS_BLOCK_SIZE
    compiler_params = (
        None
        if interpret or not pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=1)
    )
    out_u8_pad = pl.pallas_call(
        _make_bvh_indexed_pairs_pallas_kernel(total_pairs, num_nodes, num_agents, num_tri),
        out_shape=jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="bvh_indexed_pairs_blocked_pallas",
    )(
        bvh.bmin.astype(jnp.float32),
        bvh.bmax.astype(jnp.float32),
        bvh.miss_next.astype(jnp.int32),
        bvh.leaf_idx.astype(jnp.int32),
        bvh.leaf_v0.astype(jnp.float32),
        bvh.leaf_e1.astype(jnp.float32),
        bvh.leaf_e2.astype(jnp.float32),
        bvh.origin.astype(jnp.float32),
        eyes_flat.astype(jnp.float32),
        tri_i.astype(jnp.int32),
        tri_j.astype(jnp.int32),
        packed_pair_idx.astype(jnp.int32),
    )
    return out_u8_pad[:total_pairs] != jnp.uint8(0)


def bvh_indexed_pairs_blocked_pallas(
    bvh: SightBVH,
    eyes_flat: jax.Array,
    tri_i: jax.Array,
    tri_j: jax.Array,
    need_tri: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Return ``bool`` blocking mask for upper-triangle pairs via index-only prefix-sum compaction.

    Compacts only ``int32`` pair indices (``4`` bytes/pair, encoding inactive pairs as ``-1``)
    instead of full ``(p0, p1)`` endpoint buffers (``25`` bytes/pair) and gathers
    ``eyes_flat[b * A + ai]`` and ``eyes_flat[b * A + aj]`` directly inside the single-warp
    Pallas-Triton BVH traversal kernel. Preserves ``need_tri.shape`` (``(B, P)`` or ``(B * P,)``).
    """
    out_shape = need_tri.shape
    num_tri = int(tri_i.shape[0])
    total_pairs = int(need_tri.size)
    if int(bvh.bmin.shape[0]) == 0 or total_pairs == 0 or num_tri == 0:
        return jnp.zeros(out_shape, dtype=jnp.bool_)

    batch = total_pairs // num_tri
    num_agents = int(eyes_flat.shape[0]) // batch
    active_bool = jnp.reshape(need_tri.astype(jnp.bool_), (total_pairs,))
    pair_ids = jnp.where(active_bool, jnp.arange(total_pairs, dtype=jnp.int32), jnp.int32(-1))

    if total_pairs >= 8 * PALLAS_BLOCK_SIZE:
        act_i32 = active_bool.astype(jnp.int32)
        true_pos = jnp.cumsum(act_i32) - jnp.int32(1)
        false_pos = jnp.int32(total_pairs) - jnp.cumsum(jnp.int32(1) - act_i32)
        dst = jnp.where(active_bool, true_pos, false_pos)
        packed_pair_idx = jnp.empty((total_pairs,), dtype=jnp.int32).at[dst].set(pair_ids)
        packed_hit = _bvh_indexed_pairs_pallas_launch(
            bvh,
            eyes_flat,
            tri_i,
            tri_j,
            packed_pair_idx,
            num_agents=num_agents,
            interpret=interpret,
        )
        final_hit = packed_hit[dst]
    else:
        final_hit = _bvh_indexed_pairs_pallas_launch(
            bvh,
            eyes_flat,
            tri_i,
            tri_j,
            pair_ids,
            num_agents=num_agents,
            interpret=interpret,
        )
    return jnp.reshape(final_hit, out_shape).astype(jnp.bool_)


def _bvh_segments_blocked_pallas(
    bvh: SightBVH,
    p0_flat: jax.Array,
    p1_flat: jax.Array,
    active_u8: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Trace flat ``(R,)`` segments via one fused Pallas-Triton kernel launch."""
    num_rays = int(p0_flat.shape[0])
    num_nodes = int(bvh.bmin.shape[0])
    num_blocks = (num_rays + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_rays = num_blocks * PALLAS_BLOCK_SIZE
    compiler_params = (
        None
        if interpret or not pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=1)
    )
    out_u8_pad = pl.pallas_call(
        _make_bvh_pallas_kernel(num_rays, num_nodes),
        out_shape=jax.ShapeDtypeStruct((padded_rays,), jnp.uint8),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="bvh_segments_blocked_pallas",
    )(
        bvh.bmin.astype(jnp.float32),
        bvh.bmax.astype(jnp.float32),
        bvh.miss_next.astype(jnp.int32),
        bvh.leaf_idx.astype(jnp.int32),
        bvh.leaf_v0.astype(jnp.float32),
        bvh.leaf_e1.astype(jnp.float32),
        bvh.leaf_e2.astype(jnp.float32),
        bvh.origin.astype(jnp.float32),
        p0_flat.astype(jnp.float32),
        p1_flat.astype(jnp.float32),
        active_u8.astype(jnp.uint8),
    )
    return out_u8_pad[:num_rays] != jnp.uint8(0)


def _bvh_segments_blocked_fallback(
    bvh: SightBVH,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
    run_mask: jax.Array,
) -> jax.Array:
    """Pure-JAX ``jax.lax.while_loop`` BVH traversal fallback (CPU / ``disable_jit``)."""
    num_rays = int(origins.shape[0])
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
    return final_hit.astype(jnp.bool_)


def _should_use_pallas(num_rays: int, use_pallas: bool | None) -> bool:
    """Resolve whether to dispatch BVH traversal to the fused Pallas-Triton GPU kernel."""
    if num_rays <= 0:
        return False
    if use_pallas is False:
        return False
    if use_pallas is True:
        return True
    return (not bool(jax.config.jax_disable_jit)) and pallas_triton_available()


def bvh_segments_blocked(
    bvh: SightBVH,
    p0: jax.Array,
    p1: jax.Array,
    *,
    active_mask: jax.Array | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Return ``bool[...]`` marking segments ``p0 -> p1`` blocked by any triangle in ``bvh``.

    Dispatches automatically to a single fused Pallas-Triton kernel on GPU (when JIT is
    active), falling back to a pure-JAX ``jax.lax.while_loop`` on CPU or under
    ``jax.disable_jit()``. Strictly ``float32``/``int32``, zero host callbacks, and zero
    inner ``jax.jit``. Segments with ``active_mask == False`` (or degenerate length
    ``<= 2 * RAY_EPSILON``) start terminated at node ``-1`` and perform zero traversal work.
    """
    lead_shape = p0.shape[:-1]
    if int(bvh.bmin.shape[0]) == 0 or int(np.prod(lead_shape, initial=1)) == 0:
        return jnp.zeros(lead_shape, dtype=jnp.bool_)

    p0_flat = jnp.reshape(p0.astype(jnp.float32), (-1, 3))
    p1_flat = jnp.reshape(p1.astype(jnp.float32), (-1, 3))
    num_rays = int(p0_flat.shape[0])

    if _should_use_pallas(num_rays, use_pallas):
        if active_mask is not None:
            active_bool = jnp.reshape(active_mask.astype(jnp.bool_), (num_rays,))
            if num_rays >= 8 * PALLAS_BLOCK_SIZE:
                # Bijective prefix-sum compaction: packs all active rays into [0, M)
                # and inactive rays into [M, N) so inactive 32-ray warps hit block early-out.
                act_i32 = active_bool.astype(jnp.int32)
                true_pos = jnp.cumsum(act_i32) - jnp.int32(1)
                false_pos = jnp.int32(num_rays) - jnp.cumsum(jnp.int32(1) - act_i32)
                dst = jnp.where(active_bool, true_pos, false_pos)
                packed_p0 = jnp.empty_like(p0_flat).at[dst].set(p0_flat)
                packed_p1 = jnp.empty_like(p1_flat).at[dst].set(p1_flat)
                packed_act = jnp.empty((num_rays,), dtype=jnp.uint8).at[dst].set(active_bool.astype(jnp.uint8))
                packed_hit = _bvh_segments_blocked_pallas(bvh, packed_p0, packed_p1, packed_act, interpret=interpret)
                final_hit = packed_hit[dst]
            else:
                final_hit = _bvh_segments_blocked_pallas(
                    bvh, p0_flat, p1_flat, active_bool.astype(jnp.uint8), interpret=interpret
                )
        else:
            active_u8 = jnp.ones((num_rays,), dtype=jnp.uint8)
            final_hit = _bvh_segments_blocked_pallas(bvh, p0_flat, p1_flat, active_u8, interpret=interpret)
    else:
        delta = p1_flat - p0_flat
        length = jnp.linalg.norm(delta, axis=-1)
        eps2 = jnp.float32(2.0 * RAY_EPSILON)
        has_len = length > eps2
        safe_len = jnp.where(has_len, length, jnp.float32(1.0))
        dirs = delta / safe_len[:, None]
        origins = (p0_flat - bvh.origin.astype(jnp.float32)[None, :]) + dirs * jnp.float32(RAY_EPSILON)
        t_maxs = jnp.maximum(length - eps2, jnp.float32(0.0))
        run_mask = (
            has_len & jnp.reshape(active_mask.astype(jnp.bool_), (num_rays,)) if active_mask is not None else has_len
        )
        final_hit = _bvh_segments_blocked_fallback(bvh, origins, dirs, t_maxs, run_mask)
    return jnp.reshape(final_hit, lead_shape).astype(jnp.bool_)


def _leaf_triangles_closest_hit(
    v0: jax.Array,
    e1: jax.Array,
    e2: jax.Array,
    *,
    origins: jax.Array,
    dirs: jax.Array,
    best_t: jax.Array,
    best_hit: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Moller-Trumbore closest-hit test across ``LEAF_SIZE`` triangles per ray.

    Returns ``(improved[R], hit_t[R], raw_normal[R, 3])``.
    """
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    neg_bary_eps = jnp.float32(-_BARY_EPS)
    one_plus_bary_eps = jnp.float32(1.0 + _BARY_EPS)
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
    closer = jnp.where(best_hit[:, None], t < best_t[:, None], t <= best_t[:, None])
    tri_hit = (
        valid_det & (u >= neg_bary_eps) & (v >= neg_bary_eps) & (u + v <= one_plus_bary_eps) & (t >= zero) & closer
    )
    cand_t = jnp.where(tri_hit, t, jnp.float32(jnp.inf))
    min_idx = jnp.argmin(cand_t, axis=-1)
    min_t = jnp.take_along_axis(cand_t, min_idx[:, None], axis=-1)[:, 0]
    improved = jnp.any(tri_hit, axis=-1)
    r_idx = jnp.arange(origins.shape[0], dtype=jnp.int32)
    win_normal = jnp.cross(e1[r_idx, min_idx], e2[r_idx, min_idx])
    return improved, min_t, win_normal


def _normalize_hit_normals(hit: jax.Array, raw_normal: jax.Array) -> jax.Array:
    """Normalize raw triangle normals to unit vectors, returning ``(0, 0, 1)`` for misses."""
    n_norm = jnp.linalg.norm(raw_normal, axis=-1, keepdims=True)
    valid_n = hit & (n_norm[..., 0] > jnp.float32(1e-12))
    safe_norm = jnp.where(valid_n[..., None], n_norm, jnp.float32(1.0))
    default_n = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float32), raw_normal.shape)
    return jnp.where(valid_n[..., None], raw_normal / safe_norm, default_n).astype(jnp.float32)


def _pallas_load_tri_closest_hit(  # noqa: PLR0917
    leaf_refs: tuple[Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    best_hit: jax.Array,
    best_t: jax.Array,
    best_nx: jax.Array,
    best_ny: jax.Array,
    best_nz: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Test ``LEAF_SIZE`` triangles per lane in registers and retain the closest hit + raw normal."""
    v0_ref, e1_ref, e2_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    neg_bary_eps = jnp.float32(-_BARY_EPS)
    one_plus_bary_eps = jnp.float32(1.0 + _BARY_EPS)
    det_eps = jnp.float32(_DET_EPS)

    for k in range(LEAF_SIZE):
        v0x = load_fn(v0_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        v0y = load_fn(v0_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        v0z = load_fn(v0_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e1x = load_fn(e1_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e1y = load_fn(e1_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e1z = load_fn(e1_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e2x = load_fn(e2_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e2y = load_fn(e2_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e2z = load_fn(e2_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)

        px = dy * e2z - dz * e2y
        py = dz * e2x - dx * e2z
        pz = dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        valid_det = jnp.abs(det) > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)

        tx = ox - v0x
        ty = oy - v0y
        tz = oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det

        qx = ty * e1z - tz * e1y
        qy = tz * e1x - tx * e1z
        qz = tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det

        closer = jnp.where(best_hit, t < best_t, t <= best_t)
        tri_hit = (
            test_leaf
            & valid_det
            & (u >= neg_bary_eps)
            & (v >= neg_bary_eps)
            & (u + v <= one_plus_bary_eps)
            & (t >= zero)
            & closer
        )
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x

        best_hit = best_hit | tri_hit
        best_t = jnp.where(tri_hit, t, best_t)
        best_nx = jnp.where(tri_hit, nx, best_nx)
        best_ny = jnp.where(tri_hit, ny, best_ny)
        best_nz = jnp.where(tri_hit, nz, best_nz)

    return best_hit, best_t, best_nx, best_ny, best_nz


def _pallas_load_ray_inputs(
    origins_ref: Any,
    dirs_ref: Any,
    inv_dirs_ref: Any,
    t_maxs_ref: Any,
    *,
    safe_ray: jax.Array,
    active_init: jax.Array,
    load_fn: Any,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    jax.Array,
]:
    """Load masked per-ray origin, direction, inverse-direction, and tmax vectors into registers."""
    zero = jnp.float32(0.0)
    ox = load_fn(origins_ref.at[safe_ray, 0], mask=active_init, other=zero)
    oy = load_fn(origins_ref.at[safe_ray, 1], mask=active_init, other=zero)
    oz = load_fn(origins_ref.at[safe_ray, 2], mask=active_init, other=zero)
    dx = load_fn(dirs_ref.at[safe_ray, 0], mask=active_init, other=zero)
    dy = load_fn(dirs_ref.at[safe_ray, 1], mask=active_init, other=zero)
    dz = load_fn(dirs_ref.at[safe_ray, 2], mask=active_init, other=zero)
    idx = load_fn(inv_dirs_ref.at[safe_ray, 0], mask=active_init, other=zero)
    idy = load_fn(inv_dirs_ref.at[safe_ray, 1], mask=active_init, other=zero)
    idz = load_fn(inv_dirs_ref.at[safe_ray, 2], mask=active_init, other=zero)
    tmax = load_fn(t_maxs_ref.at[safe_ray], mask=active_init, other=zero)
    return (ox, oy, oz), (dx, dy, dz), (idx, idy, idz), tmax


def _make_bvh_first_hit_pallas_kernel(num_rays: int, num_nodes: int) -> Any:
    """Build the fused Pallas-Triton closest-hit BVH traversal kernel for static ``(num_rays, num_nodes)``."""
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
        run_mask_ref: Any,
        out_hit_ref: Any,
        out_t_ref: Any,
        out_normal_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        ray_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = ray_idx < jnp.int32(num_rays)
        safe_ray = jnp.minimum(ray_idx, jnp.int32(num_rays - 1))

        run_u8 = load_fn(run_mask_ref.at[safe_ray], mask=in_bounds, other=jnp.uint8(0))
        active_init = in_bounds & (run_u8 != jnp.uint8(0))

        def _trace_block() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            ray_orig, ray_dir, ray_inv_dir, tmax = _pallas_load_ray_inputs(
                origins_ref,
                dirs_ref,
                inv_dirs_ref,
                t_maxs_ref,
                safe_ray=safe_ray,
                active_init=active_init,
                load_fn=load_fn,
            )
            leaf_refs = (leaf_v0_ref, leaf_e1_ref, leaf_e2_ref)
            max_steps = jnp.int32(num_nodes)

            init_node = jnp.where(active_init, jnp.int32(0), jnp.int32(-1))
            init_hit = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
            init_zeros = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
            init_step = jnp.int32(0)

            def cond(
                state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> jax.Array:
                node, _, _, _, _, _, step = state
                return _any_lane_triton(node >= jnp.int32(0)) & (step < max_steps)

            def body(
                state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                node, best_hit, best_t, best_nx, best_ny, best_nz, step = state
                active = node >= jnp.int32(0)
                safe_node = jnp.maximum(node, jnp.int32(0))
                aabb_hit = _pallas_slab_hit(
                    bmin_ref,
                    bmax_ref,
                    safe_node,
                    active,
                    ray_orig=ray_orig,
                    ray_inv_dir=ray_inv_dir,
                    tmax=best_t,
                    load_fn=load_fn,
                )
                lidx = load_fn(leaf_idx_ref.at[safe_node], mask=aabb_hit, other=jnp.int32(-1))
                is_leaf = lidx >= jnp.int32(0)
                need_mnext = active & ((~aabb_hit) | is_leaf)
                mnext = load_fn(miss_next_ref.at[safe_node], mask=need_mnext, other=jnp.int32(-1))
                test_leaf = aabb_hit & is_leaf
                safe_lidx = jnp.maximum(lidx, jnp.int32(0))
                new_hit, new_t, new_nx, new_ny, new_nz = jax.lax.cond(
                    _any_lane_triton(test_leaf),
                    lambda: _pallas_load_tri_closest_hit(
                        leaf_refs,
                        safe_lidx,
                        test_leaf,
                        best_hit,
                        best_t,
                        best_nx,
                        best_ny,
                        best_nz,
                        ray_orig=ray_orig,
                        ray_dir=ray_dir,
                        load_fn=load_fn,
                    ),
                    lambda: (best_hit, best_t, best_nx, best_ny, best_nz),
                )
                next_node = jnp.where(
                    ~active,
                    jnp.int32(-1),
                    jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext),
                )
                return next_node, new_hit, new_t, new_nx, new_ny, new_nz, step + jnp.int32(1)

            _, final_hit, final_t, final_nx, final_ny, final_nz, _ = jax.lax.while_loop(
                cond, body, (init_node, init_hit, tmax, init_zeros, init_zeros, init_zeros, init_step)
            )
            return final_hit, final_t, final_nx, final_ny, final_nz

        def _empty_block() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            zeros = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
            return jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_), zeros, zeros, zeros, zeros

        final_hit, final_t, final_nx, final_ny, final_nz = jax.lax.cond(
            _any_lane_triton(active_init),
            _trace_block,
            _empty_block,
        )
        store_fn(out_hit_ref.at[ray_idx], final_hit.astype(jnp.uint8))
        store_fn(out_t_ref.at[ray_idx], final_t)
        store_fn(out_normal_ref.at[ray_idx, 0], final_nx)
        store_fn(out_normal_ref.at[ray_idx, 1], final_ny)
        store_fn(out_normal_ref.at[ray_idx, 2], final_nz)

    return kernel


def _bvh_raycast_first_hit_pallas(
    bvh: SightBVH,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
    run_mask: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Trace flat ``(R,)`` closest-hit rays via one fused Pallas-Triton kernel launch."""
    num_rays = int(origins.shape[0])
    num_nodes = int(bvh.bmin.shape[0])
    num_blocks = (num_rays + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_rays = num_blocks * PALLAS_BLOCK_SIZE
    inv_dirs = _safe_inv_dir(dirs)
    compiler_params = (
        None
        if interpret or not pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=1)
    )
    out_u8_pad, out_t_pad, out_raw_n_pad = pl.pallas_call(
        _make_bvh_first_hit_pallas_kernel(num_rays, num_nodes),
        out_shape=(
            jax.ShapeDtypeStruct((padded_rays,), jnp.uint8),
            jax.ShapeDtypeStruct((padded_rays,), jnp.float32),
            jax.ShapeDtypeStruct((padded_rays, 3), jnp.float32),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="bvh_raycast_first_hit_pallas",
    )(
        bvh.bmin.astype(jnp.float32),
        bvh.bmax.astype(jnp.float32),
        bvh.miss_next.astype(jnp.int32),
        bvh.leaf_idx.astype(jnp.int32),
        bvh.leaf_v0.astype(jnp.float32),
        bvh.leaf_e1.astype(jnp.float32),
        bvh.leaf_e2.astype(jnp.float32),
        origins.astype(jnp.float32),
        dirs.astype(jnp.float32),
        inv_dirs.astype(jnp.float32),
        t_maxs.astype(jnp.float32),
        run_mask.astype(jnp.uint8),
    )
    hit = out_u8_pad[:num_rays] != jnp.uint8(0)
    out_t = out_t_pad[:num_rays].astype(jnp.float32)
    out_raw_n = out_raw_n_pad[:num_rays]
    return hit, out_t, _normalize_hit_normals(hit, out_raw_n)


def _bvh_raycast_first_hit_fallback(
    bvh: SightBVH,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
    run_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure-JAX ``jax.lax.while_loop`` closest-hit BVH traversal fallback (CPU / ``disable_jit``)."""
    num_rays = int(origins.shape[0])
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
    init_t = t_maxs.astype(jnp.float32)
    init_n = jnp.zeros((num_rays, 3), dtype=jnp.float32)
    init_step = jnp.int32(0)

    def cond(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        node, _, _, _, step = state
        return jnp.any(node >= jnp.int32(0)) & (step < max_steps)

    def body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        node, best_hit, best_t, best_n, step = state
        active = node >= jnp.int32(0)
        safe_node = jnp.maximum(node, jnp.int32(0))
        aabb_hit = active & _slab_intersects(bmin[safe_node], bmax[safe_node], origins, inv_dirs, best_t)

        lidx = leaf_idx[safe_node]
        is_leaf = lidx >= jnp.int32(0)
        safe_lidx = jnp.maximum(lidx, jnp.int32(0))
        leaf_improved, leaf_t, leaf_n = _leaf_triangles_closest_hit(
            leaf_v0[safe_lidx],
            leaf_e1[safe_lidx],
            leaf_e2[safe_lidx],
            origins=origins,
            dirs=dirs,
            best_t=best_t,
            best_hit=best_hit,
        )
        take = aabb_hit & is_leaf & leaf_improved
        new_hit = best_hit | take
        new_t = jnp.where(take, leaf_t, best_t)
        new_n = jnp.where(take[:, None], leaf_n, best_n)
        next_node = jnp.where(
            ~active,
            jnp.int32(-1),
            jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node]),
        )
        return next_node, new_hit, new_t, new_n, step + jnp.int32(1)

    _, final_hit, final_t, final_raw_n, _ = jax.lax.while_loop(
        cond, body, (init_node, init_hit, init_t, init_n, init_step)
    )
    return final_hit.astype(jnp.bool_), final_t.astype(jnp.float32), _normalize_hit_normals(final_hit, final_raw_n)


def bvh_raycast_first_hit_with_normal(
    bvh: SightBVH,
    origins: jax.Array,
    dirs: jax.Array,
    max_dists: jax.Array,
    *,
    active_mask: jax.Array | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(hit, hit_dist, hit_normal)`` for the closest triangle hit along ``origins + t * dirs``.

    ``origins`` are in world coordinates, ``dirs`` are normalized internally, and ``max_dists``
    specifies the maximum segment length ``t in [0, max_dists]``. Inactive slots
    (``active_mask == False`` or ``max_dists <= 0``) start terminated at node ``-1``, perform zero
    traversal work, and return ``(False, 0.0, [0, 0, 1])`` with no NaNs. Strictly ``float32``/``int32``.
    """
    lead_shape = origins.shape[:-1]
    if int(bvh.bmin.shape[0]) == 0 or int(np.prod(lead_shape, initial=1)) == 0:
        return (
            jnp.zeros(lead_shape, dtype=jnp.bool_),
            jnp.maximum(max_dists.astype(jnp.float32), jnp.float32(0.0)),
            jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float32), (*lead_shape, 3)),
        )

    origins_flat = jnp.reshape(origins.astype(jnp.float32), (-1, 3))
    dirs_flat = jnp.reshape(dirs.astype(jnp.float32), (-1, 3))
    max_dists_flat = jnp.reshape(max_dists.astype(jnp.float32), (-1,))
    num_rays = int(origins_flat.shape[0])

    dir_len = jnp.linalg.norm(dirs_flat, axis=-1)
    valid_dir = dir_len > jnp.float32(1e-6)
    safe_dir_len = jnp.where(valid_dir, dir_len, jnp.float32(1.0))
    unit_dirs = jnp.where(
        valid_dir[:, None],
        dirs_flat / safe_dir_len[:, None],
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float32),
    )
    run_mask = valid_dir & (max_dists_flat > jnp.float32(0.0))
    if active_mask is not None:
        run_mask = run_mask & jnp.reshape(active_mask.astype(jnp.bool_), (num_rays,))
    local_origins = jnp.where(
        run_mask[:, None],
        origins_flat - bvh.origin.astype(jnp.float32)[None, :],
        jnp.float32(0.0),
    )
    t_maxs = jnp.where(run_mask, jnp.maximum(max_dists_flat, jnp.float32(0.0)), jnp.float32(0.0))

    if _should_use_pallas(num_rays, use_pallas):
        hit, hit_dist, hit_normal = _bvh_raycast_first_hit_pallas(
            bvh, local_origins, unit_dirs, t_maxs, run_mask, interpret=interpret
        )
    else:
        hit, hit_dist, hit_normal = _bvh_raycast_first_hit_fallback(bvh, local_origins, unit_dirs, t_maxs, run_mask)
    return (
        jnp.reshape(hit, lead_shape).astype(jnp.bool_),
        jnp.reshape(hit_dist, lead_shape).astype(jnp.float32),
        jnp.reshape(hit_normal, (*lead_shape, 3)).astype(jnp.float32),
    )


__all__ = [
    "LEAF_SIZE",
    "PALLAS_BLOCK_SIZE",
    "RAY_EPSILON",
    "SightBVH",
    "build_sight_bvh",
    "bvh_indexed_pairs_blocked_pallas",
    "bvh_raycast_first_hit_with_normal",
    "bvh_segments_blocked",
]
