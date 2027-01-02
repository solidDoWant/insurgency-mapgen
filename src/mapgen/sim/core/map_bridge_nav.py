"""Navigation graph packing, shortest-path matrices, blocked-link sidecars, and zone/door tables.

Builds bucketed nav area and edge arrays, ``walk_next``/``walk_dist`` routing matrices,
spawn/objective/resupply zones, door and breakable geometry arrays, and loads sidecar
blocked-link files for :mod:`mapgen.sim.core.map_bridge`.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeGuard

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, shortest_path
from scipy.spatial import cKDTree

from mapgen.sim.core.map_bridge_hull import (
    _closest_walkable_to,
    _footprint_fits_on_floor,
    _snap_local_point_to_floor,
    _snap_point_to_standable_np,
)
from mapgen.sim.core.objectives import DEFAULT_ZONE_RADIUS, ObjectiveRules
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    DEFAULT_AGENTS,
    NO_INDEX,
    SPAWN_SLOT_MIN_SPACING,
    TEAM_SECURITY,
    BucketCaps,
    pad_to_cap,
)
from mapgen.sim.doors import player_can_open
from mapgen.sim.hullfield import CELL
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap

# Sidecar JSON files emitted alongside <map>.simmap.json containing unwalkable directed nav links.
_HULL_LINKS_SUFFIX: Final = ".simhull.json"
_BORDER_LEDGES_SUFFIX: Final = ".borderledges.json"
_BLOCKED_LINKS_SUFFIXES: Final[tuple[str, ...]] = (_HULL_LINKS_SUFFIX, _BORDER_LEDGES_SUFFIX)

# Edge flag bit positions matching SimEdge attributes.
EDGE_FLAG_WALK: Final = 1 << 0
EDGE_FLAG_JUMP: Final = 1 << 1
EDGE_FLAG_DROP: Final = 1 << 2
EDGE_FLAG_LADDER: Final = 1 << 3
EDGE_FLAG_INFERRED: Final = 1 << 4
EDGE_FLAG_STOCK_BOTS: Final = 1 << 5

_EDGE_KIND_BITS: Final[dict[str, int]] = {
    "walk": EDGE_FLAG_WALK,
    "jump": EDGE_FLAG_JUMP,
    "drop": EDGE_FLAG_DROP,
    "ladder": EDGE_FLAG_LADDER,
}

# Default cap on area count for full next-hop matrix reconstruction.
DEFAULT_MAX_ALL_PAIRS_AREAS: Final = 256
# Extra spatially distributed reachable nav areas added to sparse shortest-path targets on large maps.
DEFAULT_EXTRA_ROUTED_ORDER_AREAS: Final = 256
# Minimum power-of-two column width for compact sparse walk matrices.
DEFAULT_MIN_WALK_COLS: Final = 64
# Vertical error multiplier for Z-weighted 3D nav-area lookup so floors above/below are penalized.
_Z_DISTANCE_WEIGHT: Final = 2.0
# Uniform 2D spatial grid resolution and candidate count for O(1) nearest nav-area lookup.
AREA_GRID_SIZE: Final = 64
AREA_GRID_K: Final = 32


def build_area_spatial_grid(
    area_centers: npt.NDArray[np.float32],
    num_areas: int,
    *,
    grid_size: int = AREA_GRID_SIZE,
    k_nearest: int = AREA_GRID_K,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Build a uniform 2D ``[G, G, K]`` spatial lookup grid of nearest nav area indices.

    Each cell ``(ix, iy)`` stores the ``K`` nav areas whose XY centers are closest to the
    cell center, ordered deterministically by ``(dist_xy_sq, area_idx)`` and padded with
    ``NO_INDEX`` when ``num_areas < K``. Returns ``(grid, meta)`` where ``meta`` is
    ``float32[3] = (min_x, min_y, inv_cell_size)``.
    """
    grid = np.full((grid_size, grid_size, k_nearest), NO_INDEX, dtype=np.int32)
    meta = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    if num_areas <= 0:
        return grid, meta

    xy = np.asarray(area_centers[:num_areas, :2], dtype=np.float32)
    min_x = float(np.min(xy[:, 0]))
    max_x = float(np.max(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    max_y = float(np.max(xy[:, 1]))
    extent = max(max_x - min_x, max_y - min_y, 1.0)
    cell_size = max(extent / float(grid_size), 1.0)
    inv_cell = 1.0 / cell_size
    meta = np.asarray([min_x, min_y, inv_cell], dtype=np.float32)

    if num_areas <= k_nearest:
        ids = np.arange(num_areas, dtype=np.int32)
        grid[:, :, :num_areas] = ids[None, None, :]
        return grid, meta

    coords_x = min_x + (np.arange(grid_size, dtype=np.float32) + np.float32(0.5)) * np.float32(cell_size)
    coords_y = min_y + (np.arange(grid_size, dtype=np.float32) + np.float32(0.5)) * np.float32(cell_size)
    gx, gy = np.meshgrid(coords_x, coords_y, indexing="ij")
    centers_f32 = np.stack((gx.ravel(), gy.ravel()), axis=-1)

    tree = cKDTree(xy.astype(np.float64))
    k_probe = min(num_areas, k_nearest + 1)
    dists, indices = tree.query(centers_f32.astype(np.float64), k=k_probe)
    dists_2d = np.atleast_2d(dists)
    indices_2d = np.atleast_2d(indices)

    part = indices_2d[:, :k_nearest].astype(np.int32, copy=False)
    dx = centers_f32[:, 0:1] - xy[part, 0]
    dy = centers_f32[:, 1:2] - xy[part, 1]
    part_d2 = dx * dx + dy * dy
    order = np.lexsort((part, part_d2), axis=-1)
    row_idx = np.arange(centers_f32.shape[0])[:, None]
    out_flat = part[row_idx, order].astype(np.int32)

    # Resolve any cells with a distance tie (or float32 rounding boundary) at the k-th neighbor.
    if k_probe > k_nearest:
        d_k = dists_2d[:, k_nearest - 1]
        d_next = dists_2d[:, k_nearest]
        tol = d_k * 1e-5 + 1e-5
        tied_rows = np.flatnonzero(d_next <= d_k + tol)
        if tied_rows.size > 0:
            radii = d_k[tied_rows] + tol[tied_rows]
            ball_lists = tree.query_ball_point(centers_f32[tied_rows].astype(np.float64), r=radii)
            for row, cands in zip(tied_rows.tolist(), ball_lists, strict=True):
                cand_arr = np.asarray(cands, dtype=np.int32)
                cdx = centers_f32[row, 0] - xy[cand_arr, 0]
                cdy = centers_f32[row, 1] - xy[cand_arr, 1]
                cd2 = cdx * cdx + cdy * cdy
                c_order = np.lexsort((cand_arr, cd2))
                out_flat[row] = cand_arr[c_order[:k_nearest]]

    grid[:, :, :] = out_flat.reshape(grid_size, grid_size, k_nearest)
    return grid, meta


def _compute_walk_matrices(
    num_areas: int,
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
    edge_dist: npt.NDArray[np.float32],
    area_cap: int,
    *,
    max_all_pairs_areas: int,
    target_indices: Sequence[int] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Build padded ``(walk_next[cap, cap], walk_dist[cap, cap])`` navigation matrices.

    Runs shortest paths on the transposed directed graph ``graph.T`` so predecessor
    ``pred_rev[i, src]`` directly yields the first hop from ``src`` toward target ``dst``
    without Python path reconstruction loops. When ``num_areas > max_all_pairs_areas``,
    populates shortest-path columns for the deduplicated ``target_indices`` (stage
    objectives and spawn areas) so multi-hop routing works on large real maps.
    """
    walk_next = np.full((area_cap, area_cap), NO_INDEX, dtype=np.int32)
    walk_dist = np.full((area_cap, area_cap), np.float32(np.inf), dtype=np.float32)
    if num_areas <= 0:
        return walk_next, walk_dist

    idx = np.arange(num_areas, dtype=np.int32)
    walk_next[idx, idx] = idx
    walk_dist[idx, idx] = np.float32(0.0)

    if edge_src.size == 0:
        return walk_next, walk_dist

    # Keep the minimum-weight direct edge per ordered pair so CSR assembly never sums parallel edges.
    weights = np.maximum(edge_dist, np.float32(1e-3))
    best_edges: dict[tuple[int, int], float] = {}
    for src, dst, w in zip(edge_src.tolist(), edge_dst.tolist(), weights.tolist(), strict=True):
        if 0 <= src < num_areas and 0 <= dst < num_areas and src != dst:
            key = (src, dst)
            prev = best_edges.get(key)
            if prev is None or w < prev:
                best_edges[key] = w
                walk_dist[src, dst] = np.float32(w)
                walk_next[src, dst] = np.int32(dst)

    if not best_edges:
        return walk_next, walk_dist

    u_arr = np.fromiter((k[0] for k in best_edges), dtype=np.int32, count=len(best_edges))
    v_arr = np.fromiter((k[1] for k in best_edges), dtype=np.int32, count=len(best_edges))
    w_arr = np.fromiter(best_edges.values(), dtype=np.float64, count=len(best_edges))
    graph = csr_matrix((w_arr, (u_arr, v_arr)), shape=(num_areas, num_areas))
    rev_graph = graph.T.tocsr()

    if num_areas <= max_all_pairs_areas:
        dist_rev, pred_rev = shortest_path(rev_graph, directed=True, return_predecessors=True)
        # In rev_graph (v -> u), shortest path from dst to src gives next hop src -> pred_rev[dst, src].
        dist_t = np.where(np.isfinite(dist_rev), dist_rev, np.inf).T.astype(np.float32)
        walk_dist[:num_areas, :num_areas] = np.minimum(walk_dist[:num_areas, :num_areas], dist_t)
        pred_t = pred_rev.T
        valid_pred = pred_t >= 0
        walk_next[:num_areas, :num_areas] = np.where(
            valid_pred,
            pred_t.astype(np.int32),
            walk_next[:num_areas, :num_areas],
        )
        walk_next[idx, idx] = idx
        walk_dist[idx, idx] = np.float32(0.0)
    elif target_indices:
        dedup_targets = sorted({int(t) for t in target_indices if 0 <= int(t) < num_areas})
        if dedup_targets:
            tgt_arr = np.asarray(dedup_targets, dtype=np.int32)
            dist_rev, pred_rev = shortest_path(
                rev_graph,
                directed=True,
                indices=tgt_arr,
                return_predecessors=True,
            )
            dist_cols = np.where(np.isfinite(dist_rev), dist_rev, np.inf).T.astype(np.float32)
            pred_cols = pred_rev.T
            walk_dist[:num_areas, tgt_arr] = np.minimum(walk_dist[:num_areas, tgt_arr], dist_cols)
            valid_pred = pred_cols >= 0
            walk_next[:num_areas, tgt_arr] = np.where(
                valid_pred,
                pred_cols.astype(np.int32),
                walk_next[:num_areas, tgt_arr],
            )
            walk_next[tgt_arr, tgt_arr] = tgt_arr
            walk_dist[tgt_arr, tgt_arr] = np.float32(0.0)

    return walk_next, walk_dist


def _scatter_walk_next_impl(
    area_cap: int,
    edges: tuple[jax.Array, jax.Array],
    sp: tuple[jax.Array, jax.Array, jax.Array],
    diag_idx: jax.Array,
) -> jax.Array:
    edge_u, edge_v = edges
    sp_rows, sp_cols, sp_next = sp
    out = jnp.full((area_cap, area_cap), NO_INDEX, dtype=jnp.int32)
    out = out.at[edge_u, edge_v].set(edge_v)
    out = out.at[sp_rows, sp_cols].set(sp_next)
    return out.at[diag_idx, diag_idx].set(diag_idx)


def _scatter_walk_dist_impl(
    area_cap: int,
    edges: tuple[jax.Array, jax.Array, jax.Array],
    sp: tuple[jax.Array, jax.Array, jax.Array],
    diag_idx: jax.Array,
) -> jax.Array:
    edge_u, edge_v, edge_w = edges
    sp_rows, sp_cols, sp_dist = sp
    out = jnp.full((area_cap, area_cap), jnp.float32(jnp.inf), dtype=jnp.float32)
    out = out.at[edge_u, edge_v].set(edge_w)
    out = out.at[sp_rows, sp_cols].set(sp_dist)
    return out.at[diag_idx, diag_idx].set(jnp.float32(0.0))


_JIT_SCATTER_WALK_NEXT = jax.jit(_scatter_walk_next_impl, static_argnums=(0,))
_JIT_SCATTER_WALK_DIST = jax.jit(_scatter_walk_dist_impl, static_argnums=(0,))


@dataclass(frozen=True, slots=True)
class _Sparse2DHint:
    """Precomputed COO triplets for direct ``$sparse_2d`` serialization without scanning a dense 2D buffer."""

    rows: npt.NDArray[np.int32]
    cols: npt.NDArray[np.int32]
    vals: npt.NDArray[Any]
    shape: tuple[int, int]
    dtype: np.dtype[Any]
    fill_json: int | str


def _put_walk_array(arr: npt.NDArray[Any], device: jax.Device | None) -> jax.Array:
    if device is not None:
        return jax.device_put(arr, device)
    return jnp.asarray(arr)


def _build_walk_sparse_hints(
    walk_next_np: npt.NDArray[np.int32],
    walk_dist_np: npt.NDArray[np.float32],
    area_cap: int,
    cand_rows: npt.NDArray[np.int32],
    cand_cols: npt.NDArray[np.int32],
    *,
    sparse_min_elements: int,
    sparse_max_fill_fraction: float,
) -> tuple[_Sparse2DHint | None, _Sparse2DHint | None]:
    """Extract sorted row-major ``$sparse_2d`` COO hints from known populated walk-matrix coordinates."""
    total_elems = area_cap * area_cap
    if total_elems < sparse_min_elements or area_cap > int(np.iinfo(np.int32).max):
        return None, None
    max_nnz = int(total_elems * sparse_max_fill_fraction)
    if cand_rows.size == 0:
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_f = np.zeros((0,), dtype=np.float32)
        return (
            _Sparse2DHint(empty_i, empty_i, empty_i, (area_cap, area_cap), np.dtype(np.int32), -1),
            _Sparse2DHint(empty_i, empty_i, empty_f, (area_cap, area_cap), np.dtype(np.float32), "inf"),
        )

    cap_i64 = np.int64(area_cap)
    unique_keys = np.unique(cand_rows.astype(np.int64) * cap_i64 + cand_cols.astype(np.int64))
    rows = (unique_keys // cap_i64).astype(np.int32)
    cols = (unique_keys % cap_i64).astype(np.int32)

    next_vals = walk_next_np[rows, cols]
    keep_next = next_vals != np.int32(NO_INDEX)
    next_hint: _Sparse2DHint | None = None
    if int(np.count_nonzero(keep_next)) < max_nnz:
        next_hint = _Sparse2DHint(
            rows=rows[keep_next],
            cols=cols[keep_next],
            vals=np.ascontiguousarray(next_vals[keep_next]),
            shape=(area_cap, area_cap),
            dtype=np.dtype(np.int32),
            fill_json=-1,
        )

    dist_vals = walk_dist_np[rows, cols]
    keep_dist = dist_vals != np.float32(np.inf)
    dist_hint: _Sparse2DHint | None = None
    if int(np.count_nonzero(keep_dist)) < max_nnz:
        dist_hint = _Sparse2DHint(
            rows=rows[keep_dist],
            cols=cols[keep_dist],
            vals=np.ascontiguousarray(dist_vals[keep_dist]),
            shape=(area_cap, area_cap),
            dtype=np.dtype(np.float32),
            fill_json="inf",
        )
    return next_hint, dist_hint


def _collect_large_walk_coo(
    num_areas: int,
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
    edge_dist: npt.NDArray[np.float32],
    target_indices: Sequence[int] | None,
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
]:
    """Extract deduplicated direct edges and target-column shortest-path entries for large maps."""
    empty_i = np.zeros((0,), dtype=np.int32)
    empty_f = np.zeros((0,), dtype=np.float32)
    if edge_src.size == 0:
        return empty_i, empty_i, empty_f, empty_i, empty_i, empty_i, empty_f

    weights = np.maximum(edge_dist, np.float32(1e-3))
    best_edges: dict[tuple[int, int], float] = {}
    for src, dst, w in zip(edge_src.tolist(), edge_dst.tolist(), weights.tolist(), strict=True):
        if 0 <= src < num_areas and 0 <= dst < num_areas and src != dst:
            key = (src, dst)
            prev = best_edges.get(key)
            if prev is None or w < prev:
                best_edges[key] = w
    if not best_edges:
        return empty_i, empty_i, empty_f, empty_i, empty_i, empty_i, empty_f

    u_arr = np.fromiter((k[0] for k in best_edges), dtype=np.int32, count=len(best_edges))
    v_arr = np.fromiter((k[1] for k in best_edges), dtype=np.int32, count=len(best_edges))
    w_arr64 = np.fromiter(best_edges.values(), dtype=np.float64, count=len(best_edges))
    w_arr32 = w_arr64.astype(np.float32)

    if not target_indices:
        return u_arr, v_arr, w_arr32, empty_i, empty_i, empty_i, empty_f

    dedup_targets = sorted({int(t) for t in target_indices if 0 <= int(t) < num_areas})
    if not dedup_targets:
        return u_arr, v_arr, w_arr32, empty_i, empty_i, empty_i, empty_f

    graph = csr_matrix((w_arr64, (u_arr, v_arr)), shape=(num_areas, num_areas))
    rev_graph = graph.T.tocsr()
    tgt_arr = np.asarray(dedup_targets, dtype=np.int32)
    dist_rev, pred_rev = shortest_path(rev_graph, directed=True, indices=tgt_arr, return_predecessors=True)
    dist_cols = np.where(np.isfinite(dist_rev), dist_rev, np.inf).T.astype(np.float32)
    pred_cols = pred_rev.T
    r_idx, c_idx = np.nonzero(pred_cols >= 0)
    return (
        u_arr,
        v_arr,
        w_arr32,
        r_idx.astype(np.int32),
        tgt_arr[c_idx].astype(np.int32),
        pred_cols[r_idx, c_idx].astype(np.int32),
        dist_cols[r_idx, c_idx].astype(np.float32),
    )


def _assemble_walk_matrices_cpu(
    area_cap: int,
    idx: npt.NDArray[np.int32],
    edges: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float32]],
    sp: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float32]],
    *,
    device: jax.Device,
    collect_hints: bool,
    sparse_min_elements: int,
    sparse_max_fill_fraction: float,
) -> tuple[jax.Array, jax.Array, _Sparse2DHint | None, _Sparse2DHint | None]:
    """Assemble dense ``walk_next`` / ``walk_dist`` on CPU NumPy and extract optional sparse hints."""
    u_arr, v_arr, w_arr32 = edges
    sp_rows, sp_cols, sp_next, sp_dist = sp

    walk_next_np = np.full((area_cap, area_cap), NO_INDEX, dtype=np.int32)
    if u_arr.size > 0:
        walk_next_np[u_arr, v_arr] = v_arr
    if sp_rows.size > 0:
        walk_next_np[sp_rows, sp_cols] = sp_next
    walk_next_np[idx, idx] = idx

    walk_dist_np = np.full((area_cap, area_cap), np.float32(np.inf), dtype=np.float32)
    if u_arr.size > 0:
        walk_dist_np[u_arr, v_arr] = w_arr32
    if sp_rows.size > 0:
        walk_dist_np[sp_rows, sp_cols] = sp_dist
    walk_dist_np[idx, idx] = np.float32(0.0)

    next_hint: _Sparse2DHint | None = None
    dist_hint: _Sparse2DHint | None = None
    if collect_hints:
        cand_rows = np.concatenate((u_arr, sp_rows, idx))
        cand_cols = np.concatenate((v_arr, sp_cols, idx))
        next_hint, dist_hint = _build_walk_sparse_hints(
            walk_next_np,
            walk_dist_np,
            area_cap,
            cand_rows,
            cand_cols,
            sparse_min_elements=sparse_min_elements,
            sparse_max_fill_fraction=sparse_max_fill_fraction,
        )

    walk_next_j = jax.device_put(walk_next_np, device)
    del walk_next_np
    walk_dist_j = jax.device_put(walk_dist_np, device)
    del walk_dist_np
    return walk_next_j, walk_dist_j, next_hint, dist_hint


def _compute_walk_matrices_with_hints(
    num_areas: int,
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
    edge_dist: npt.NDArray[np.float32],
    area_cap: int,
    *,
    max_all_pairs_areas: int,
    target_indices: Sequence[int] | None = None,
    device: jax.Device | None = None,
    collect_hints: bool = False,
    sparse_min_elements: int = 262_144,
    sparse_max_fill_fraction: float = 0.25,
) -> tuple[jax.Array, jax.Array, _Sparse2DHint | None, _Sparse2DHint | None]:
    """Build padded ``(walk_next, walk_dist)`` on ``device`` with optional ``$sparse_2d`` cache hints.

    When ``device`` is a CPU device, large walk matrices are assembled directly in NumPy on host
    memory and wrapped onto ``device`` without touching GPU VRAM or running a dense D2H roundtrip.
    """
    if num_areas <= max_all_pairs_areas or num_areas <= 0:
        walk_next_np, walk_dist_np = _compute_walk_matrices(
            num_areas,
            edge_src,
            edge_dst,
            edge_dist,
            area_cap,
            max_all_pairs_areas=max_all_pairs_areas,
            target_indices=target_indices,
        )
        return _put_walk_array(walk_next_np, device), _put_walk_array(walk_dist_np, device), None, None

    idx = np.arange(num_areas, dtype=np.int32)
    u_arr, v_arr, w_arr32, sp_rows, sp_cols, sp_next, sp_dist = _collect_large_walk_coo(
        num_areas, edge_src, edge_dst, edge_dist, target_indices
    )
    if device is not None and device.platform == "cpu":
        return _assemble_walk_matrices_cpu(
            area_cap,
            idx,
            (u_arr, v_arr, w_arr32),
            (sp_rows, sp_cols, sp_next, sp_dist),
            device=device,
            collect_hints=collect_hints,
            sparse_min_elements=sparse_min_elements,
            sparse_max_fill_fraction=sparse_max_fill_fraction,
        )

    walk_next_j = _JIT_SCATTER_WALK_NEXT(area_cap, (u_arr, v_arr), (sp_rows, sp_cols, sp_next), idx)
    walk_dist_j = _JIT_SCATTER_WALK_DIST(area_cap, (u_arr, v_arr, w_arr32), (sp_rows, sp_cols, sp_dist), idx)
    if device is not None:
        walk_next_j = jax.device_put(walk_next_j, device)
        walk_dist_j = jax.device_put(walk_dist_j, device)
    return walk_next_j, walk_dist_j, None, None


def _bucket_walk_cols(num_targets: int) -> int:
    """Round ``num_targets`` up to a power-of-two column capacity (minimum 64)."""
    n = max(DEFAULT_MIN_WALK_COLS, int(num_targets))
    return 1 << (n - 1).bit_length()


def _compute_compact_walk_matrices(
    num_areas: int,
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
    edge_dist: npt.NDArray[np.float32],
    area_cap: int,
    *,
    target_indices: Sequence[int] | None = None,
    device: jax.Device | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build compact ``(walk_next[N, K], walk_dist[N, K], walk_target_col[N], walk_target_areas[K])``.

    Populates shortest-path columns only for deduplicated ``target_indices`` with ``K``
    bucket-padded to a power of two (minimum 64), avoiding dense ``[N, N]`` padding slabs
    on large maps (``num_areas > max_all_pairs_areas``).
    """
    dedup_targets = (
        sorted({int(t) for t in target_indices if 0 <= int(t) < num_areas})
        if (target_indices and num_areas > 0)
        else []
    )
    walk_cols = _bucket_walk_cols(len(dedup_targets))
    walk_next = np.full((area_cap, walk_cols), NO_INDEX, dtype=np.int32)
    walk_dist = np.full((area_cap, walk_cols), np.float32(np.inf), dtype=np.float32)
    walk_target_col = np.full((area_cap,), NO_INDEX, dtype=np.int32)
    walk_target_areas = np.full((walk_cols,), NO_INDEX, dtype=np.int32)

    if dedup_targets:
        k_len = len(dedup_targets)
        tgt_arr = np.asarray(dedup_targets, dtype=np.int32)
        col_idx = np.arange(k_len, dtype=np.int32)
        walk_target_col[tgt_arr] = col_idx
        walk_target_areas[:k_len] = tgt_arr
        walk_next[tgt_arr, col_idx] = tgt_arr
        walk_dist[tgt_arr, col_idx] = np.float32(0.0)

        if edge_src.size > 0:
            weights = np.maximum(edge_dist, np.float32(1e-3))
            best_edges: dict[tuple[int, int], float] = {}
            for src, dst, w in zip(edge_src.tolist(), edge_dst.tolist(), weights.tolist(), strict=True):
                if 0 <= src < num_areas and 0 <= dst < num_areas and src != dst:
                    key = (src, dst)
                    prev = best_edges.get(key)
                    if prev is None or w < prev:
                        best_edges[key] = w
            if best_edges:
                u_arr = np.fromiter((k[0] for k in best_edges), dtype=np.int32, count=len(best_edges))
                v_arr = np.fromiter((k[1] for k in best_edges), dtype=np.int32, count=len(best_edges))
                w_arr64 = np.fromiter(best_edges.values(), dtype=np.float64, count=len(best_edges))
                graph = csr_matrix((w_arr64, (u_arr, v_arr)), shape=(num_areas, num_areas))
                rev_graph = graph.T.tocsr()
                dist_rev, pred_rev = shortest_path(
                    rev_graph,
                    directed=True,
                    indices=tgt_arr,
                    return_predecessors=True,
                )
                dist_cols = np.where(np.isfinite(dist_rev), dist_rev, np.inf).T.astype(np.float32)
                pred_cols = pred_rev.T
                walk_dist[:num_areas, :k_len] = np.minimum(walk_dist[:num_areas, :k_len], dist_cols)
                valid_pred = pred_cols >= 0
                walk_next[:num_areas, :k_len] = np.where(
                    valid_pred,
                    pred_cols.astype(np.int32),
                    walk_next[:num_areas, :k_len],
                )
                walk_next[tgt_arr, col_idx] = tgt_arr
                walk_dist[tgt_arr, col_idx] = np.float32(0.0)

    return (
        _put_walk_array(walk_next, device),
        _put_walk_array(walk_dist, device),
        _put_walk_array(walk_target_col, device),
        _put_walk_array(walk_target_areas, device),
    )


def _compute_walk_matrices_jax(
    num_areas: int,
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
    edge_dist: npt.NDArray[np.float32],
    area_cap: int,
    *,
    max_all_pairs_areas: int,
    target_indices: Sequence[int] | None = None,
    device: jax.Device | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Build padded ``(walk_next[cap, cap], walk_dist[cap, cap])`` directly as JAX arrays.

    For small maps (``num_areas <= max_all_pairs_areas``), delegates to :func:`_compute_walk_matrices`.
    For large maps, scatters only the sparse diagonal, direct edges, and target columns directly into
    JAX buffers (or directly in CPU NumPy when ``device`` is CPU) so two dense ``area_cap x area_cap``
    NumPy copies are never held alongside GPU buffers.
    """
    walk_next_j, walk_dist_j, _, _ = _compute_walk_matrices_with_hints(
        num_areas,
        edge_src,
        edge_dst,
        edge_dist,
        area_cap,
        max_all_pairs_areas=max_all_pairs_areas,
        target_indices=target_indices,
        device=device,
        collect_hints=False,
    )
    return walk_next_j, walk_dist_j


def _build_nav_arrays(
    areas: Sequence[SimArea],
    edges: Sequence[SimEdge],
    blocked_links: frozenset[tuple[int, int]],
    caps: BucketCaps,
    origin_shift: npt.NDArray[np.float32],
) -> tuple[
    dict[int, int],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int16],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int16],
    npt.NDArray[np.float32],
    int,
]:
    """Pack nav areas and edges into power-of-two bucketed NumPy arrays."""
    num_areas = len(areas)
    area_id_to_idx: dict[int, int] = {area.id: i for i, area in enumerate(areas)}
    sx, sy = float(origin_shift[0]), float(origin_shift[1])

    centers = np.zeros((num_areas, 3), dtype=np.float32)
    rects = np.zeros((num_areas, 4), dtype=np.float32)
    heights = np.zeros((num_areas, 2), dtype=np.float32)

    for i, area in enumerate(areas):
        centers[i, 0] = float(area.center[0]) - sx
        centers[i, 1] = float(area.center[1]) - sy
        centers[i, 2] = float(area.center[2])
        xs = [float(c[0]) - sx for c in area.corners]
        ys = [float(c[1]) - sy for c in area.corners]
        zs = [float(c[2]) for c in area.corners]
        rects[i] = (min(xs), min(ys), max(xs), max(ys))
        heights[i] = (min(zs), max(zs))

    src_list: list[int] = []
    dst_list: list[int] = []
    flag_list: list[int] = []
    dist_list: list[float] = []

    for edge in edges:
        if edge.kind != "ladder" and (edge.source, edge.target) in blocked_links:
            continue
        si = area_id_to_idx.get(edge.source)
        di = area_id_to_idx.get(edge.target)
        if si is None or di is None:
            continue
        flags = _EDGE_KIND_BITS.get(edge.kind, EDGE_FLAG_WALK)
        if edge.inferred:
            flags |= EDGE_FLAG_INFERRED
        if edge.stock_bots:
            flags |= EDGE_FLAG_STOCK_BOTS
        src_list.append(si)
        dst_list.append(di)
        flag_list.append(flags)
        dist_list.append(max(float(edge.distance), 1e-3))

    valid_edges = len(src_list)
    edge_src_raw = np.asarray(src_list, dtype=np.int32)
    edge_dst_raw = np.asarray(dst_list, dtype=np.int32)
    edge_flags_raw = np.asarray(flag_list, dtype=np.int16)
    edge_dist_raw = np.asarray(dist_list, dtype=np.float32)

    centers_pad = (
        pad_to_cap(centers, caps.areas, axis=0, fill_value=0.0)
        if num_areas > 0
        else np.zeros((caps.areas, 3), dtype=np.float32)
    )
    rects_pad = (
        pad_to_cap(rects, caps.areas, axis=0, fill_value=0.0)
        if num_areas > 0
        else np.zeros((caps.areas, 4), dtype=np.float32)
    )
    heights_pad = (
        pad_to_cap(heights, caps.areas, axis=0, fill_value=0.0)
        if num_areas > 0
        else np.zeros((caps.areas, 2), dtype=np.float32)
    )
    edge_src_pad = (
        pad_to_cap(edge_src_raw, caps.edges, axis=0, fill_value=NO_INDEX)
        if valid_edges > 0
        else np.full((caps.edges,), NO_INDEX, dtype=np.int32)
    )
    edge_dst_pad = (
        pad_to_cap(edge_dst_raw, caps.edges, axis=0, fill_value=NO_INDEX)
        if valid_edges > 0
        else np.full((caps.edges,), NO_INDEX, dtype=np.int32)
    )
    edge_flags_pad = (
        pad_to_cap(edge_flags_raw, caps.edges, axis=0, fill_value=0)
        if valid_edges > 0
        else np.zeros((caps.edges,), dtype=np.int16)
    )

    return (
        area_id_to_idx,
        centers_pad.astype(np.float32),
        rects_pad.astype(np.float32),
        heights_pad.astype(np.float32),
        edge_src_pad.astype(np.int32),
        edge_dst_pad.astype(np.int32),
        edge_flags_pad.astype(np.int16),
        edge_src_raw,
        edge_dst_raw,
        edge_flags_raw,
        edge_dist_raw,
        valid_edges,
    )


def _pad_nav_edges(
    edge_src_raw: npt.NDArray[np.int32],
    edge_dst_raw: npt.NDArray[np.int32],
    edge_flags_raw: npt.NDArray[np.int16],
    edge_cap: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int16]]:
    """Pad raw nav edge arrays up to ``edge_cap``."""
    valid_edges = int(edge_src_raw.size)
    edge_src_pad = (
        pad_to_cap(edge_src_raw, edge_cap, axis=0, fill_value=NO_INDEX)
        if valid_edges > 0
        else np.full((edge_cap,), NO_INDEX, dtype=np.int32)
    )
    edge_dst_pad = (
        pad_to_cap(edge_dst_raw, edge_cap, axis=0, fill_value=NO_INDEX)
        if valid_edges > 0
        else np.full((edge_cap,), NO_INDEX, dtype=np.int32)
    )
    edge_flags_pad = (
        pad_to_cap(edge_flags_raw, edge_cap, axis=0, fill_value=0)
        if valid_edges > 0
        else np.zeros((edge_cap,), dtype=np.int16)
    )
    return (
        edge_src_pad.astype(np.int32),
        edge_dst_pad.astype(np.int32),
        edge_flags_pad.astype(np.int16),
    )


def _ring_grid_offsets(spacing: float, max_ring: int = 4) -> list[tuple[float, float]]:
    """Return concentric square-lattice XY offsets around ``(0, 0)`` ordered by radius."""
    offsets: list[tuple[float, float]] = []
    for ring in range(1, max_ring + 1):
        ring_pts: list[tuple[int, int]] = []
        for ix in range(-ring, ring + 1):
            for iy in range(-ring, ring + 1):
                if max(abs(ix), abs(iy)) == ring:
                    ring_pts.append((ix, iy))
        ring_pts.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], abs(p[0]), p[0], p[1]))
        offsets.extend((float(ix) * spacing, float(iy) * spacing) for ix, iy in ring_pts)
    return offsets


def _try_append_spawn_slot(
    selected: list[npt.NDArray[np.float32]],
    point: tuple[float, float, float],
    *,
    min_sq: float,
    require_floor: bool,
    require_footprint: bool,
    floor_grid: npt.NDArray[np.float32] | None,
    free_grid: npt.NDArray[np.float32] | None = None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
    allow_snap: bool = False,
) -> bool:
    """Append ``point`` to ``selected`` if sufficiently spaced and (when required) floor-valid."""
    px, py, pz = point
    use_z = pz
    if floor_grid is not None:
        if require_footprint:
            ok, snapped_z = _footprint_fits_on_floor(
                px,
                py,
                pz,
                floor_grid=floor_grid,
                free_grid=free_grid,
                origin_xy=origin_xy,
                origin_shift=origin_shift,
                cell_size=cell_size,
            )
            if not ok and allow_snap and free_grid is not None:
                found, sx, sy, sz = _snap_point_to_standable_np(
                    px,
                    py,
                    pz,
                    floor_grid=floor_grid,
                    free_grid=free_grid,
                    origin_xy=origin_xy,
                    origin_shift=origin_shift,
                    cell_size=cell_size,
                )
                if found:
                    px, py, snapped_z, ok = sx, sy, sz, True
        else:
            ok, snapped_z = _snap_local_point_to_floor(
                px, py, pz, floor_grid=floor_grid, origin_xy=origin_xy, origin_shift=origin_shift, cell_size=cell_size
            )
        if require_floor and not ok:
            return False
        if ok:
            use_z = snapped_z
    if not all((px - float(s[0])) ** 2 + (py - float(s[1])) ** 2 >= min_sq for s in selected):
        return False
    selected.append(np.asarray([px, py, use_z], dtype=np.float32))
    return True


def _build_spawn_slots(
    points: Sequence[tuple[float, float, float]],
    area_ids: Sequence[int],
    area_id_to_idx: Mapping[int, int],
    centers_shifted: npt.NDArray[np.float32],
    center: npt.NDArray[np.float32],
    *,
    num_slots: int,
    origin_shift: npt.NDArray[np.float32],
    floor_grid: npt.NDArray[np.float32] | None = None,
    free_grid: npt.NDArray[np.float32] | None = None,
    origin_xy: npt.NDArray[np.float32] | None = None,
    cell_size: float = CELL,
    min_spacing: float = SPAWN_SLOT_MIN_SPACING,
) -> npt.NDArray[np.float32]:
    """Select ``num_slots`` non-overlapping floor-snapped spawn positions for one stage/team."""
    target_n = max(1, int(num_slots))
    sx, sy = float(origin_shift[0]), float(origin_shift[1])
    min_sq = float(min_spacing) * float(min_spacing) - 1e-3
    selected: list[npt.NDArray[np.float32]] = []
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])

    def _fill(
        candidates: Iterable[tuple[float, float, float]],
        *,
        require_floor: bool,
        require_footprint: bool,
        allow_snap: bool = False,
    ) -> None:
        for cand in candidates:
            if len(selected) >= target_n:
                break
            _try_append_spawn_slot(
                selected,
                cand,
                min_sq=min_sq,
                require_floor=require_floor,
                require_footprint=require_footprint,
                floor_grid=floor_grid,
                free_grid=free_grid,
                origin_xy=origin_xy,
                origin_shift=origin_shift,
                cell_size=cell_size,
                allow_snap=allow_snap,
            )

    raw_pts = [(float(pt[0]) - sx, float(pt[1]) - sy, float(pt[2])) for pt in points]
    # 1. Prefer distinct standable raw map spawn points (snapping non-standable ones when free_grid is present).
    if free_grid is not None:
        _fill(raw_pts, require_floor=True, require_footprint=True, allow_snap=True)
    else:
        _fill(raw_pts, require_floor=True, require_footprint=False)

    # 2. Ensure the resolved zone center is included when raw points were empty or unwalkable.
    if free_grid is not None:
        _fill(((cx, cy, cz),), require_floor=True, require_footprint=True, allow_snap=True)
    else:
        _fill(((cx, cy, cz),), require_floor=False, require_footprint=False)

    # 3. Expand along a walkable concentric ring/grid around center spaced by >= min_spacing.
    ring_offsets = _ring_grid_offsets(min_spacing, max_ring=4)
    if floor_grid is not None:
        _fill(((cx + dx, cy + dy, cz) for dx, dy in ring_offsets), require_floor=True, require_footprint=True)

    # 4. Try distinct standable nav area centers belonging to the spawn zone.
    nav_cands = [
        (
            float(centers_shifted[area_id_to_idx[aid]][0]),
            float(centers_shifted[area_id_to_idx[aid]][1]),
            float(centers_shifted[area_id_to_idx[aid]][2]),
        )
        for aid in area_ids
        if aid in area_id_to_idx
    ]
    _fill(nav_cands, require_floor=floor_grid is not None, require_footprint=free_grid is not None)

    if floor_grid is not None and len(selected) < target_n:
        _fill(((cx + dx, cy + dy, cz) for dx, dy in ring_offsets), require_floor=True, require_footprint=False)

    # 5. Final non-overlapping lattice fallback so no two agents ever overlap at reset.
    if len(selected) < target_n:
        _fill(((cx, cy, cz),), require_floor=False, require_footprint=False)
    ring = 1
    while len(selected) < target_n:
        _fill(
            ((cx + dx, cy + dy, cz) for dx, dy in _ring_grid_offsets(min_spacing, max_ring=ring)),
            require_floor=False,
            require_footprint=False,
        )
        ring += 1

    return np.stack(selected[:target_n], axis=0).astype(np.float32)


def _zone_center(
    points: Sequence[tuple[float, float, float]],
    area_ids: Sequence[int],
    area_id_to_idx: Mapping[int, int],
    centers_shifted: npt.NDArray[np.float32],
    *,
    origin_shift: npt.NDArray[np.float32],
    fallback: npt.NDArray[np.float32],
    floor_grid: npt.NDArray[np.float32] | None = None,
    free_grid: npt.NDArray[np.float32] | None = None,
    origin_xy: npt.NDArray[np.float32] | None = None,
    cell_size: float = CELL,
) -> npt.NDArray[np.float32]:
    sx, sy = float(origin_shift[0]), float(origin_shift[1])
    valid_area_idxs = [area_id_to_idx[aid] for aid in area_ids if aid in area_id_to_idx]
    zone_centers = centers_shifted[valid_area_idxs] if valid_area_idxs else np.zeros((0, 3), dtype=np.float32)

    def _finalize(pt: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        out = pt.copy()
        if floor_grid is None:
            return out
        if free_grid is not None:
            found, fx, fy, fz = _snap_point_to_standable_np(
                float(out[0]),
                float(out[1]),
                float(out[2]),
                floor_grid=floor_grid,
                free_grid=free_grid,
                origin_xy=origin_xy,
                origin_shift=origin_shift,
                cell_size=cell_size,
            )
            if found:
                return np.asarray([fx, fy, fz], dtype=np.float32)
        ok, snapped_z = _snap_local_point_to_floor(
            float(out[0]),
            float(out[1]),
            float(out[2]),
            floor_grid=floor_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if ok:
            out[2] = np.float32(snapped_z)
        return out

    if points:
        arr = np.asarray(points, dtype=np.float32)
        shifted_pts = np.stack([arr[:, 0] - sx, arr[:, 1] - sy, arr[:, 2]], axis=1).astype(np.float32)
        pools: tuple[npt.NDArray[np.float32], ...] = (shifted_pts, zone_centers, centers_shifted)
        mean = shifted_pts.mean(axis=0).astype(np.float32)
    elif zone_centers.shape[0] > 0:
        pools = (zone_centers, centers_shifted)
        mean = zone_centers.mean(axis=0).astype(np.float32)
    else:
        return _finalize(fallback)

    if floor_grid is None:
        return mean
    for pool in pools:
        picked = _closest_walkable_to(
            pool,
            mean,
            floor_grid=floor_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if picked is not None:
            return _finalize(picked)
    return _finalize(mean)


def _build_zones_and_rules(
    sim_map: SimMap,
    area_id_to_idx: Mapping[int, int],
    centers_shifted: npt.NDArray[np.float32],
    origin_shift: npt.NDArray[np.float32],
    *,
    num_areas: int,
    num_spawn_slots: int = max(1, DEFAULT_AGENTS // 2),
    floor_grid: npt.NDArray[np.float32] | None = None,
    free_grid: npt.NDArray[np.float32] | None = None,
    origin_xy: npt.NDArray[np.float32] | None = None,
    cell_size: float = CELL,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    ObjectiveRules,
]:
    """Convert ``sim_map.stages`` into objective, spawn, spawn-slot, and resupply arrays plus ``ObjectiveRules``."""
    sx, sy = float(origin_shift[0]), float(origin_shift[1])
    slot_count = max(1, int(num_spawn_slots))
    first_center = centers_shifted[0].copy() if num_areas > 0 else np.zeros((3,), dtype=np.float32)
    last_center = centers_shifted[max(0, num_areas - 1)].copy() if num_areas > 0 else np.zeros((3,), dtype=np.float32)
    if floor_grid is not None:
        ok_f, z_f = _snap_local_point_to_floor(
            float(first_center[0]),
            float(first_center[1]),
            float(first_center[2]),
            floor_grid=floor_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if ok_f:
            first_center[2] = np.float32(z_f)
        ok_l, z_l = _snap_local_point_to_floor(
            float(last_center[0]),
            float(last_center[1]),
            float(last_center[2]),
            floor_grid=floor_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if ok_l:
            last_center[2] = np.float32(z_l)

    stages = sim_map.stages
    attacking_team = int(sim_map.attacking_team) if sim_map.attacking_team is not None else TEAM_SECURITY

    if not stages:
        mid = 0.5 * (first_center + last_center)
        obj_zones = np.asarray([[mid[0], mid[1], mid[2], DEFAULT_ZONE_RADIUS, 0.0]], dtype=np.float32)
        spawns = np.asarray([[first_center, last_center]], dtype=np.float32)
        att_slots = _build_spawn_slots(
            (),
            (),
            area_id_to_idx,
            centers_shifted,
            first_center,
            num_slots=slot_count,
            origin_shift=origin_shift,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            cell_size=cell_size,
        )
        def_slots = _build_spawn_slots(
            (),
            (),
            area_id_to_idx,
            centers_shifted,
            last_center,
            num_slots=slot_count,
            origin_shift=origin_shift,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            cell_size=cell_size,
        )
        spawn_pts = np.asarray([[att_slots, def_slots]], dtype=np.float32)
        resupply = np.asarray(
            [
                [first_center[0], first_center[1], first_center[2], DEFAULT_ZONE_RADIUS],
                [last_center[0], last_center[1], last_center[2], DEFAULT_ZONE_RADIUS],
            ],
            dtype=np.float32,
        )
        rules = ObjectiveRules(num_stages=1, stage_is_cache=(False,), attacking_team=attacking_team)
        return obj_zones, spawns, spawn_pts, resupply, rules

    num_stages = len(stages)
    obj_zones = np.zeros((num_stages, 5), dtype=np.float32)
    spawns = np.zeros((num_stages, 2, 3), dtype=np.float32)
    spawn_pts = np.zeros((num_stages, 2, slot_count, 3), dtype=np.float32)
    cache_flags: list[bool] = []

    for i, stage in enumerate(stages):
        if stage.objective is not None:
            pos = stage.objective.position
            obj_xyz = np.asarray([float(pos[0]) - sx, float(pos[1]) - sy, float(pos[2])], dtype=np.float32)
            is_cache = stage.objective.kind == "cache"
        else:
            obj_xyz = 0.5 * (first_center + last_center)
            is_cache = False
        cache_flags.append(is_cache)
        obj_zones[i] = (obj_xyz[0], obj_xyz[1], obj_xyz[2], DEFAULT_ZONE_RADIUS, 1.0 if is_cache else 0.0)

        att_zone = stage.attacker_spawn
        def_zone = stage.defender_spawn
        att_xyz = (
            _zone_center(
                att_zone.spawn_points,
                att_zone.nav_areas,
                area_id_to_idx,
                centers_shifted,
                origin_shift=origin_shift,
                fallback=first_center,
                floor_grid=floor_grid,
                free_grid=free_grid,
                origin_xy=origin_xy,
                cell_size=cell_size,
            )
            if att_zone is not None
            else first_center.copy()
        )
        def_xyz = (
            _zone_center(
                def_zone.spawn_points,
                def_zone.nav_areas,
                area_id_to_idx,
                centers_shifted,
                origin_shift=origin_shift,
                fallback=last_center,
                floor_grid=floor_grid,
                free_grid=free_grid,
                origin_xy=origin_xy,
                cell_size=cell_size,
            )
            if def_zone is not None
            else last_center.copy()
        )
        spawns[i, 0] = att_xyz
        spawns[i, 1] = def_xyz
        spawn_pts[i, 0] = _build_spawn_slots(
            () if att_zone is None else att_zone.spawn_points,
            () if att_zone is None else att_zone.nav_areas,
            area_id_to_idx,
            centers_shifted,
            att_xyz,
            num_slots=slot_count,
            origin_shift=origin_shift,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            cell_size=cell_size,
        )
        spawn_pts[i, 1] = _build_spawn_slots(
            () if def_zone is None else def_zone.spawn_points,
            () if def_zone is None else def_zone.nav_areas,
            area_id_to_idx,
            centers_shifted,
            def_xyz,
            num_slots=slot_count,
            origin_shift=origin_shift,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            cell_size=cell_size,
        )

    resupply = np.asarray(
        [
            [spawns[0, 0, 0], spawns[0, 0, 1], spawns[0, 0, 2], DEFAULT_ZONE_RADIUS],
            [spawns[0, 1, 0], spawns[0, 1, 1], spawns[0, 1, 2], DEFAULT_ZONE_RADIUS],
        ],
        dtype=np.float32,
    )
    rules = ObjectiveRules(
        num_stages=num_stages,
        stage_is_cache=tuple(cache_flags),
        attacking_team=attacking_team,
    )
    return obj_zones, spawns, spawn_pts, resupply, rules


def _weighted_d2(
    centers_shifted: npt.NDArray[np.float32],
    point: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Compute Z-weighted squared distance ``dx^2 + dy^2 + (2*dz)^2`` from ``point`` to each center."""
    diff = centers_shifted - point[None, :]
    z_weight = np.float32(_Z_DISTANCE_WEIGHT)
    return np.asarray(diff[:, 0] ** 2 + diff[:, 1] ** 2 + (z_weight * diff[:, 2]) ** 2, dtype=np.float32)


def _build_nav_reachability(
    num_areas: int,
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
) -> tuple[csr_matrix | None, npt.NDArray[np.bool_]]:
    """Build directed CSR nav graph and return mask for the largest weakly connected component."""
    if num_areas <= 0:
        return None, np.zeros((0,), dtype=np.bool_)
    valid_edge = (edge_src >= 0) & (edge_src < num_areas) & (edge_dst >= 0) & (edge_dst < num_areas)
    u = edge_src[valid_edge]
    v = edge_dst[valid_edge]
    if u.size == 0:
        return None, np.ones((num_areas,), dtype=np.bool_)
    graph = csr_matrix((np.ones((u.size,), dtype=np.int8), (u, v)), shape=(num_areas, num_areas))
    n_comp, labels = connected_components(graph, directed=False, return_labels=True)
    if n_comp <= 0:
        return graph, np.ones((num_areas,), dtype=np.bool_)
    largest = int(np.argmax(np.bincount(labels, minlength=n_comp)))
    return graph, (labels == largest).astype(np.bool_)


def _forward_reachable(
    graph: csr_matrix | None,
    num_areas: int,
    seeds: Sequence[int],
) -> npt.NDArray[np.bool_]:
    """Return boolean mask of nav areas forward-reachable along directed edges from ``seeds``."""
    mask = np.zeros((num_areas,), dtype=np.bool_)
    if num_areas <= 0:
        return mask
    valid_seeds = [int(s) for s in seeds if 0 <= int(s) < num_areas]
    if not valid_seeds:
        return mask
    if graph is None:
        for s in valid_seeds:
            mask[s] = True
        return mask
    for s in valid_seeds:
        visited = breadth_first_order(graph, s, directed=True, return_predecessors=False)
        mask[visited] = True
    return mask


def _pick_nearest_area(
    centers_shifted: npt.NDArray[np.float32],
    point: npt.NDArray[np.float32],
    *candidate_masks: npt.NDArray[np.bool_],
) -> int:
    """Return Z-weighted 3D-nearest area index matching the first non-empty candidate mask."""
    d2 = _weighted_d2(centers_shifted, point)
    for mask in candidate_masks:
        if mask.size == centers_shifted.shape[0] and bool(np.any(mask)):
            return int(np.argmin(np.where(mask, d2, np.float32(np.inf))))
    return int(np.argmin(d2))


def _pick_nearest_area_3d(
    centers_shifted: npt.NDArray[np.float32],
    point: npt.NDArray[np.float32],
    *candidate_masks: npt.NDArray[np.bool_],
) -> int:
    """Return 3D Euclidean-nearest area index matching the first non-empty candidate mask."""
    diff = centers_shifted - point[None, :]
    d2 = np.asarray(diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2, dtype=np.float32)
    for mask in candidate_masks:
        if mask.size == centers_shifted.shape[0] and bool(np.any(mask)):
            return int(np.argmin(np.where(mask, d2, np.float32(np.inf))))
    return int(np.argmin(d2))


def _pick_stage_objective_area(
    centers_shifted: npt.NDArray[np.float32],
    obj_pt: npt.NDArray[np.float32],
    stage_obj_mask: npt.NDArray[np.bool_],
    reach_tiers: Sequence[npt.NDArray[np.bool_]],
    main_comp: npt.NDArray[np.bool_],
) -> int:
    """Select one stage's reachable objective area, preferring ``stage_obj_mask`` by 3D distance."""
    has_stage_obj = bool(np.any(stage_obj_mask))
    if has_stage_obj:
        for tier in reach_tiers:
            cand = stage_obj_mask & tier
            if bool(np.any(cand)):
                return _pick_nearest_area_3d(centers_shifted, obj_pt, cand)

    # Fallback: nearest reachable area (using stage_obj_mask mean Z when available
    # so mid-air trigger_capture_area Z does not pull the lookup onto a roof).
    fallback_pt = obj_pt.copy()
    if has_stage_obj:
        fallback_pt[2] = np.float32(np.mean(centers_shifted[stage_obj_mask, 2]))
    return _pick_nearest_area(
        centers_shifted,
        fallback_pt,
        *reach_tiers,
        stage_obj_mask,
        main_comp,
    )


def _select_extra_routed_targets(
    centers_shifted: npt.NDArray[np.float32],
    existing_targets: Sequence[int],
    candidate_mask: npt.NDArray[np.bool_],
    max_extra: int,
) -> list[int]:
    """Deterministically select up to ``max_extra`` spatially distributed reachable nav areas.

    Uses greedy farthest-point sampling in Z-weighted 3D coordinates seeded with
    ``existing_targets`` so added sparse shortest-path targets cover corridors and floors evenly.
    """
    num_areas = int(centers_shifted.shape[0])
    if max_extra <= 0 or num_areas <= 0:
        return []

    avail = candidate_mask.astype(np.bool_, copy=True)
    seeds = [int(t) for t in existing_targets if 0 <= int(t) < num_areas]
    if seeds:
        avail[seeds] = False
    cand_indices = np.flatnonzero(avail)
    if cand_indices.size == 0:
        return []
    if cand_indices.size <= max_extra:
        return [int(i) for i in cand_indices.tolist()]

    scaled = centers_shifted.astype(np.float32, copy=True)
    scaled[:, 2] *= np.float32(_Z_DISTANCE_WEIGHT)
    cand_pts = scaled[cand_indices]

    min_d2 = np.full((cand_indices.size,), np.float32(np.inf), dtype=np.float32)
    for seed_idx in seeds:
        diff = cand_pts - scaled[seed_idx][None, :]
        d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
        np.minimum(min_d2, d2, out=min_d2)

    chosen: list[int] = []
    used = np.zeros((cand_indices.size,), dtype=np.bool_)
    for _ in range(max_extra):
        scores = np.where(used, np.float32(-1.0), min_d2)
        best_local = int(np.argmax(scores))
        if used[best_local]:
            break
        used[best_local] = True
        chosen.append(int(cand_indices[best_local]))
        diff = cand_pts - cand_pts[best_local][None, :]
        d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
        np.minimum(min_d2, d2, out=min_d2)
    return chosen


def _resolve_nav_targets_and_objective_areas(
    sim_map: SimMap,
    area_id_to_idx: Mapping[int, int],
    centers_shifted: npt.NDArray[np.float32],
    obj_zones: npt.NDArray[np.float32],
    spawn_zones: npt.NDArray[np.float32],
    *,
    area_cap: int | None = None,
    edge_src: npt.NDArray[np.int32] | None = None,
    edge_dst: npt.NDArray[np.int32] | None = None,
    extra_routed_areas: int = DEFAULT_EXTRA_ROUTED_ORDER_AREAS,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_], list[int]]:
    """Precompute per-stage ``objective_area_idx``, ``objective_area_mask``, and nav target indices.

    For each stage, selects the area in ``stage.objective_areas`` reachable from the
    attacker spawn with smallest 3D Euclidean distance to ``stage.objective.position``,
    distinguishing stacked floors while remaining inside the stage's capture areas.
    Falls back to the nearest reachable area (using the objective areas' floor Z when
    available) or any stage objective area if the graph has no reachable areas.
    """
    num_stages = int(obj_zones.shape[0])
    num_areas = int(centers_shifted.shape[0])
    resolved_cap = num_areas if area_cap is None else max(int(area_cap), num_areas)
    objective_area_mask = np.zeros((num_stages, resolved_cap), dtype=np.bool_)
    if num_areas == 0:
        return np.full((num_stages,), NO_INDEX, dtype=np.int32), objective_area_mask, []

    graph: csr_matrix | None = None
    main_comp = np.ones((num_areas,), dtype=np.bool_)
    if edge_src is not None and edge_dst is not None:
        graph, main_comp = _build_nav_reachability(num_areas, edge_src, edge_dst)
    has_out = np.asarray(graph.indptr[1:] > graph.indptr[:-1], dtype=np.bool_) if graph is not None else main_comp

    att_areas: list[int] = []
    targets: set[int] = set()
    for s in range(spawn_zones.shape[0]):
        att_idx = _pick_nearest_area(centers_shifted, spawn_zones[s, 0, :3], main_comp & has_out, main_comp)
        def_idx = _pick_nearest_area(centers_shifted, spawn_zones[s, 1, :3], main_comp & has_out, main_comp)
        att_areas.append(att_idx)
        targets.add(att_idx)
        targets.add(def_idx)

    reach_all_att = _forward_reachable(graph, num_areas, att_areas) if graph is not None else main_comp
    reach_att0 = _forward_reachable(graph, num_areas, att_areas[:1]) if (graph is not None and att_areas) else main_comp

    objective_area_idx = np.full((num_stages,), NO_INDEX, dtype=np.int32)
    for s in range(num_stages):
        stage_obj_mask = np.zeros((num_areas,), dtype=np.bool_)
        if s < len(sim_map.stages):
            valid_idxs = [area_id_to_idx[aid] for aid in sim_map.stages[s].objective_areas if aid in area_id_to_idx]
            if valid_idxs:
                stage_obj_mask[valid_idxs] = True
                objective_area_mask[s, valid_idxs] = True

        if graph is not None and s < len(att_areas):
            reach_atts = _forward_reachable(graph, num_areas, (att_areas[s],))
            reach_tiers: tuple[npt.NDArray[np.bool_], ...] = (
                reach_att0 & reach_atts,
                reach_atts,
                reach_att0,
                reach_all_att,
            )
        else:
            reach_tiers = (reach_all_att,)

        picked = _pick_stage_objective_area(
            centers_shifted,
            obj_zones[s, :3],
            stage_obj_mask,
            reach_tiers,
            main_comp,
        )
        objective_area_idx[s] = np.int32(picked)
        if 0 <= picked < resolved_cap and bool(np.any(stage_obj_mask)):
            objective_area_mask[s, picked] = True
        targets.add(picked)

    if extra_routed_areas > 0:
        pool_mask = reach_all_att if bool(np.any(reach_all_att)) else main_comp
        targets.update(_select_extra_routed_targets(centers_shifted, sorted(targets), pool_mask, extra_routed_areas))

    return objective_area_idx, objective_area_mask, sorted(targets)


def _collect_nav_target_indices(
    centers_shifted: npt.NDArray[np.float32],
    obj_zones: npt.NDArray[np.float32],
    spawn_zones: npt.NDArray[np.float32],
    *,
    edge_src: npt.NDArray[np.int32] | None = None,
    edge_dst: npt.NDArray[np.int32] | None = None,
) -> list[int]:
    """Return deduplicated Z-weighted nearest reachable nav area indices for objectives and spawns."""
    num_areas = int(centers_shifted.shape[0])
    if num_areas == 0:
        return []

    graph: csr_matrix | None = None
    main_comp = np.ones((num_areas,), dtype=np.bool_)
    if edge_src is not None and edge_dst is not None:
        graph, main_comp = _build_nav_reachability(num_areas, edge_src, edge_dst)

    att_areas: list[int] = []
    targets: set[int] = set()
    for s in range(spawn_zones.shape[0]):
        att_idx = _pick_nearest_area(centers_shifted, spawn_zones[s, 0, :3], main_comp)
        def_idx = _pick_nearest_area(centers_shifted, spawn_zones[s, 1, :3], main_comp)
        att_areas.append(att_idx)
        targets.add(att_idx)
        targets.add(def_idx)

    reach_all_att = _forward_reachable(graph, num_areas, att_areas) if graph is not None else main_comp
    reach_att0 = _forward_reachable(graph, num_areas, att_areas[:1]) if (graph is not None and att_areas) else main_comp

    for s in range(obj_zones.shape[0]):
        obj_pt = obj_zones[s, :3]
        if graph is not None and s < len(att_areas):
            reach_atts = _forward_reachable(graph, num_areas, (att_areas[s],))
            reach_both = reach_att0 & reach_atts
            obj_idx = _pick_nearest_area(
                centers_shifted,
                obj_pt,
                reach_both,
                reach_atts,
                reach_att0,
                reach_all_att,
                main_comp,
            )
        else:
            obj_idx = _pick_nearest_area(centers_shifted, obj_pt, reach_all_att, main_comp)
        targets.add(obj_idx)

    return sorted(targets)


def _count_doors_and_breakables(doors: Sequence[SimDoor]) -> tuple[int, int]:
    num_doors = sum(1 for d in doors if d.kind == "door")
    num_breakables = sum(1 for d in doors if d.kind == "breakable")
    return num_doors, num_breakables


def _build_door_and_breakable_arrays(
    doors: Sequence[SimDoor],
    caps: BucketCaps,
    origin_shift: npt.NDArray[np.float32],
) -> tuple[
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.bool_] | None,
    npt.NDArray[np.bool_] | None,
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.int8] | None,
    npt.NDArray[np.bool_] | None,
]:
    """Pack ``SimDoor`` entries into padded door and breakable geometry arrays."""
    door_entries = [d for d in doors if d.kind == "door"]
    brk_entries = [d for d in doors if d.kind == "breakable"]
    sx, sy = float(origin_shift[0]), float(origin_shift[1])

    door_bounds: npt.NDArray[np.float32] | None = None
    door_valid: npt.NDArray[np.bool_] | None = None
    door_player_openable: npt.NDArray[np.bool_] | None = None
    if door_entries:
        raw_bounds = np.asarray(
            [
                [
                    min(float(d.mins[0]), float(d.maxs[0])) - sx,
                    min(float(d.mins[1]), float(d.maxs[1])) - sy,
                    min(float(d.mins[2]), float(d.maxs[2])),
                    max(float(d.mins[0]), float(d.maxs[0])) - sx,
                    max(float(d.mins[1]), float(d.maxs[1])) - sy,
                    max(float(d.mins[2]), float(d.maxs[2])),
                ]
                for d in door_entries
            ],
            dtype=np.float32,
        )
        raw_valid = np.ones((len(door_entries),), dtype=np.bool_)
        raw_openable = np.asarray([player_can_open(d) for d in door_entries], dtype=np.bool_)
        door_bounds = pad_to_cap(raw_bounds, caps.doors, axis=0, fill_value=0.0).astype(np.float32)
        door_valid = pad_to_cap(raw_valid, caps.doors, axis=0, fill_value=False).astype(np.bool_)
        door_player_openable = pad_to_cap(raw_openable, caps.doors, axis=0, fill_value=False).astype(np.bool_)

    brk_bounds: npt.NDArray[np.float32] | None = None
    brk_kind: npt.NDArray[np.int8] | None = None
    brk_valid: npt.NDArray[np.bool_] | None = None
    if brk_entries:
        raw_b_bounds = np.asarray(
            [
                [
                    min(float(d.mins[0]), float(d.maxs[0])) - sx,
                    min(float(d.mins[1]), float(d.maxs[1])) - sy,
                    min(float(d.mins[2]), float(d.maxs[2])),
                    max(float(d.mins[0]), float(d.maxs[0])) - sx,
                    max(float(d.mins[1]), float(d.maxs[1])) - sy,
                    max(float(d.mins[2]), float(d.maxs[2])),
                ]
                for d in brk_entries
            ],
            dtype=np.float32,
        )
        raw_b_kind = np.asarray(
            [BREAKABLE_WINDOW if d.glass else BREAKABLE_CRATE for d in brk_entries],
            dtype=np.int8,
        )
        raw_b_valid = np.ones((len(brk_entries),), dtype=np.bool_)
        brk_bounds = pad_to_cap(raw_b_bounds, caps.breakables, axis=0, fill_value=0.0).astype(np.float32)
        brk_kind = pad_to_cap(raw_b_kind, caps.breakables, axis=0, fill_value=0).astype(np.int8)
        brk_valid = pad_to_cap(raw_b_valid, caps.breakables, axis=0, fill_value=False).astype(np.bool_)

    return door_bounds, door_valid, door_player_openable, brk_bounds, brk_kind, brk_valid


def _is_exact_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_blocked_document(
    document: object,
    path: Path,
    *,
    map_name: str | None,
    nav_sha256: str | None,
) -> list[object]:
    if not isinstance(document, dict):
        raise ValueError(f"blocked links sidecar {path} is not a JSON object")
    doc_map = document.get("map")
    if map_name is not None and isinstance(doc_map, str) and doc_map != map_name:
        raise ValueError(f"blocked links sidecar {path} is for map {doc_map!r}, expected {map_name!r}")
    doc_nav = document.get("nav_sha256")
    if nav_sha256 is not None and doc_nav is not None and doc_nav != nav_sha256:
        raise ValueError(f"blocked links sidecar {path} has mismatched nav_sha256 ({doc_nav!r} != {nav_sha256!r})")
    raw_blocked = document.get("blocked")
    if not isinstance(raw_blocked, list):
        raise ValueError(f"blocked links sidecar {path} is missing a 'blocked' list")
    return raw_blocked


def _read_blocked_links_file(
    path: Path,
    *,
    map_name: str | None = None,
    nav_sha256: str | None = None,
) -> frozenset[tuple[int, int]]:
    """Read directed ``(src, dst)`` blocked link pairs from a sidecar JSON file.

    Returns an empty set when the file is absent. Raises :class:`ValueError` when an
    existing sidecar file is unreadable, invalid JSON, malformed, or stamped for a
    different map or nav digest.
    """
    if not path.is_file():
        return frozenset()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"blocked links sidecar {path} could not be read: {error}") from error
    raw_blocked = _validate_blocked_document(document, path, map_name=map_name, nav_sha256=nav_sha256)
    pairs: set[tuple[int, int]] = set()
    for entry in raw_blocked:
        if isinstance(entry, (list, tuple)) and len(entry) == 2 and _is_exact_int(entry[0]) and _is_exact_int(entry[1]):
            pairs.add((int(entry[0]), int(entry[1])))
        else:
            raise ValueError(f"blocked links sidecar {path} contains malformed pair {entry!r}")
    return frozenset(pairs)


def load_blocked_links_sidecar(
    sim_cache: Path,
    map_name: str,
    *,
    nav_sha256: str | None = None,
) -> frozenset[tuple[int, int]]:
    """Load blocked directed nav links from sidecar files beside ``<map_name>.simmap.json``.

    Reads ``<map_name>.simhull.json`` and ``<map_name>.borderledges.json`` when present in
    ``sim_cache`` and returns the union of their ``blocked`` pairs. Returns an empty set when
    no sidecar files exist. Raises :class:`ValueError` if an existing sidecar file is
    unreadable, invalid, or mismatched to ``map_name`` / ``nav_sha256``.
    """
    if not map_name or Path(map_name).name != map_name or map_name in {".", ".."}:
        return frozenset()
    blocked: set[tuple[int, int]] = set()
    for suffix in _BLOCKED_LINKS_SUFFIXES:
        sidecar = sim_cache / f"{map_name}{suffix}"
        if sidecar.is_file():
            blocked.update(_read_blocked_links_file(sidecar, map_name=map_name, nav_sha256=nav_sha256))
    return frozenset(blocked)
