"""HullField rasterization, multi-floor height extraction, and standable snapping for ``map_bridge``.

Builds tiled ``HullField`` volumes from collision meshes, extracts sorted multi-floor
height and headroom grids, rasterizes nav-area fallbacks, computes cover masks, and snaps
area centers and spawn candidates to same-storey standable cells.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import gc
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim._hullfield_build import MeshTriangles, _grid, _is_wall, _side_widths
from mapgen.sim.core.sight import bake_clearance_sdfs
from mapgen.sim.core.state import (
    MAX_FLOOR_LAYERS,
    SPAWN_FLOOR_MAX_ABOVE_Z,
    SPAWN_FLOOR_MAX_BELOW_Z,
)
from mapgen.sim.hullfield import (
    _PARTS,
    CELL,
    CLEARANCE,
    FATAL_DROP,
    HULL_HALF_WIDTH,
    LAYERS,
    STANCE_HEIGHTS,
    STEP_HEIGHT,
    STRIDE,
    HullField,
    _fits,
    field_hits_many,
    fields_from_hits,
    hull_move,
)
from mapgen.sim.hullroutes import walked_areas, without_doors
from mapgen.sim.map import SimArea, SimEdge, SimMap
from mapgen.sim.regions import RegionError, read_mesh
from mapgen.sim.sightfield import RISE as SIGHT_RISE
from mapgen.sim.sightfield import SightField
from mapgen.workerpool import trim_heap

_SIMMESH_SUFFIX: Final = ".simmesh.npz"

# Fallback grid border padding (cells) when rasterizing nav areas without a HullField.
_FALLBACK_BORDER_CELLS: Final = 4
# Vertical merge threshold (world units) for collapsing same-storey floor surfaces.
FLOOR_LAYER_MERGE_Z: Final[float] = 28.0
# Vertical match tolerance (world units) when verifying spawn/objective floor coverage.
_STOREY_MATCH_TOL_Z: Final[float] = 40.0
# Standing and crouching clearance heights (world units) from hullfield.
_STAND_CLEARANCE: Final = float(STANCE_HEIGHTS[0])
_CROUCH_CLEARANCE: Final = float(STANCE_HEIGHTS[1])
# Tile side (cells) when streaming a collision mesh into a HullField to bound peak RSS.
_HULL_TILE_CELLS: Final = 256
# Number of tiles batched together into ``field_hits_many`` + ``fields_from_hits`` (~64 MB peak RAM).
_HULL_TILE_BATCH: Final = 16
# Approximate eye height range in SightField z-boxes for low-cover detection.
_LOW_COVER_MAX_Z: Final = 52.0
_LOW_COVER_EYE_Z: Final = 64.0
# Maximum XY search radius (world units) when snapping non-standable area centers or spawn slots.
_STANDABLE_SNAP_MAX_RADIUS: Final[float] = 64.0
# Same-storey Z band (world units) when snapping non-standable area centers or spawn slots.
_STANDABLE_SNAP_MAX_BELOW_Z: Final[float] = 48.0
_STANDABLE_SNAP_MAX_ABOVE_Z: Final[float] = float(STEP_HEIGHT)
# Standing-hull link-passability filtering constants (matching hullroutes._SLACK=4).
_LINK_PASS_SLACK: Final[int] = 4
_LINK_PASS_CHUNK: Final[int] = 2048
_LINK_PASS_CELLS_MIN: Final[int] = 65536

# Float32 constants for the vectorized pure-NumPy CPU link-passability fast path.
_F32_CELL: Final[np.float32] = np.float32(CELL)
_F32_HULL_HALF: Final[np.float32] = np.float32(HULL_HALF_WIDTH)
_F32_STEP: Final[np.float32] = np.float32(STEP_HEIGHT)
_F32_CLEARANCE: Final[np.float32] = np.float32(CLEARANCE)
_F32_STRIDE: Final[np.float32] = np.float32(STRIDE)
_F32_FATAL_DROP: Final[np.float32] = np.float32(FATAL_DROP)
_F32_STAND: Final[np.float32] = np.float32(_STAND_CLEARANCE)
_F32_EPS: Final[np.float32] = np.float32(1e-6)
_F32_ONE: Final[np.float32] = np.float32(1.0)
_F32_ZERO: Final[np.float32] = np.float32(0.0)
_F32_NEG_INF: Final[np.float32] = np.float32(-np.inf)
_HULL_SPAN: Final[int] = round(2 * HULL_HALF_WIDTH / CELL) + 1
_HULL_SPAN_OFFSETS: Final[npt.NDArray[np.int32]] = np.arange(_HULL_SPAN, dtype=np.int32)
_F32_PARTS: Final[tuple[np.float32, ...]] = tuple(np.float32(p) for p in _PARTS)


def _ladder_cells_pad(n_cells: int) -> int:
    """Power-of-four padded flat cell count so XLA compiles at most one kernel per map size tier."""
    cap = _LINK_PASS_CELLS_MIN
    while cap < n_cells:
        cap *= 4
    return cap


@jax.jit
def _batch_link_passable(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origin: jax.Array,
    nx: jax.Array,
    ny: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    moves: jax.Array,
) -> jax.Array:
    """Evaluate standing-hull link passability over a fixed-size batch using flat-indexed buffers and ``while_loop``."""
    grid = (flat_floors, flat_free, origin, jnp.int32(0), nx, ny)
    height = jnp.float32(_STAND_CLEARANCE)
    start_ok, _ = jax.vmap(lambda s: _fits(grid, s[2], s[:2], height, STEP_HEIGHT))(starts)
    _, settled = jax.vmap(lambda e: _fits(grid, e[2], e[:2], height, STEP_HEIGHT))(ends)
    level = jnp.where(jnp.isfinite(settled), settled, ends[:, 2])

    def _step_one(h: jax.Array, e: jax.Array) -> tuple[jax.Array, jax.Array]:
        offset = e[:2] - h[:2]
        distance = jnp.linalg.norm(offset)
        move = offset * jnp.minimum(1.0, STRIDE / jnp.maximum(distance, 1e-6))
        target = h.at[:2].add(move)
        moved = hull_move(grid, h, target, height)
        # The mover lets a hull out of solid space; a link must not lead through it that way.
        fits, _ = _fits(grid, moved[2], moved[:2], height, 0.0)
        good = fits & (h[2] - moved[2] < FATAL_DROP)
        return moved, good

    def _cond(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        step_idx, _, ok = carry
        return jnp.any(ok & (step_idx < moves))

    def _body(carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        step_idx, here, ok = carry
        active = ok & (step_idx < moves)
        moved, good = jax.vmap(_step_one)(here, ends)
        next_here = jnp.where(active[:, None], moved, here)
        next_ok = jnp.where(active, ok & good, ok)
        return step_idx + jnp.int32(1), next_here, next_ok

    _, there, final_ok = jax.lax.while_loop(_cond, _body, (jnp.int32(0), starts, start_ok))
    close = jnp.linalg.norm((there - ends)[:, :2], axis=-1) <= CELL
    result: jax.Array = close & (jnp.abs(there[:, 2] - level) <= STEP_HEIGHT) & final_ok
    return result


def _filter_links_jax(  # noqa: PLR0917
    hf_floors: npt.NDArray[np.float32],
    hf_free: npt.NDArray[np.float32],
    hf_origin: npt.NDArray[np.float32],
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    moves_all: npt.NDArray[np.int32],
) -> npt.NDArray[np.bool_]:
    """Run ``_batch_link_passable`` over flat-indexed ladder-padded buffers with fixed chunk size."""
    nx, ny = int(hf_floors.shape[0]), int(hf_floors.shape[1])
    n_cells = nx * ny
    cells_pad = _ladder_cells_pad(n_cells)
    flat_floors = np.full((cells_pad, LAYERS), -np.inf, dtype=np.float32)
    flat_free = np.zeros((cells_pad, LAYERS), dtype=np.float32)
    flat_floors[:n_cells] = hf_floors.reshape(n_cells, LAYERS)
    flat_free[:n_cells] = hf_free.reshape(n_cells, LAYERS)

    floors_j = jax.device_put(flat_floors)
    free_j = jax.device_put(flat_free)
    origin_j = jax.device_put(hf_origin)
    nx_j = jax.device_put(np.int32(nx))
    ny_j = jax.device_put(np.int32(ny))
    del flat_floors, flat_free

    order = np.argsort(moves_all, kind="mergesort")
    passed_all = np.zeros((int(starts.shape[0]),), dtype=np.bool_)
    for first in range(0, int(order.size), _LINK_PASS_CHUNK):
        part = order[first : first + _LINK_PASS_CHUNK]
        count = int(part.size)
        pad_n = _LINK_PASS_CHUNK - count
        if pad_n > 0:
            s_batch = np.pad(starts[part], ((0, pad_n), (0, 0)))
            e_batch = np.pad(ends[part], ((0, pad_n), (0, 0)))
            m_batch = np.pad(moves_all[part], (0, pad_n), constant_values=np.int32(0))
        else:
            s_batch = starts[part]
            e_batch = ends[part]
            m_batch = moves_all[part]
        passed = _batch_link_passable(
            floors_j,
            free_j,
            origin_j,
            nx_j,
            ny_j,
            jax.device_put(s_batch),
            jax.device_put(e_batch),
            jax.device_put(m_batch),
        )
        passed_all[part] = np.asarray(passed, dtype=np.bool_)[:count]

    del floors_j, free_j, origin_j, nx_j, ny_j
    return passed_all


def _fits_np(  # noqa: PLR0917
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    origin: npt.NDArray[np.float32],
    z: npt.NDArray[np.float32],
    xy: npt.NDArray[np.float32],
    height: np.float32,
    rise: np.float32,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float32]]:
    """Vectorized pure-NumPy float32 counterpart of ``hullfield._fits``."""
    nx, ny = int(floors.shape[0]), int(floors.shape[1])
    base = np.floor((xy - _F32_HULL_HALF - origin) / _F32_CELL).astype(np.int32) + np.int32(1)
    ii = base[..., 0:1] + _HULL_SPAN_OFFSETS
    jj = base[..., 1:2] + _HULL_SPAN_OFFSETS
    inside = ((ii >= 0) & (ii < nx))[..., :, None] & ((jj >= 0) & (jj < ny))[..., None, :]
    near = (origin[0] + ii.astype(np.float32) * _F32_CELL <= xy[..., 0:1] + _F32_HULL_HALF)[..., :, None] & (
        origin[1] + jj.astype(np.float32) * _F32_CELL <= xy[..., 1:2] + _F32_HULL_HALF
    )[..., None, :]
    ci = np.clip(ii, 0, max(nx - 1, 0))
    cj = np.clip(jj, 0, max(ny - 1, 0))
    f = floors[ci[..., :, None], cj[..., None, :]]
    room = free[ci[..., :, None], cj[..., None, :]]
    f = np.where(inside[..., None], f, _F32_NEG_INF)
    z_rise = z[..., None, None, None] + rise
    reach = (f <= z_rise) & near[..., None]
    under = np.where(reach, f, _F32_NEG_INF)
    support = np.max(under, axis=(-3, -2, -1))
    wall = np.any((f > z_rise) & (f < support[..., None, None, None] + height) & near[..., None], axis=(-3, -2, -1))
    layer = np.argmax(under, axis=-1)
    floor = np.max(under, axis=-1)
    roof = floor + np.take_along_axis(room, layer[..., None], axis=-1)[..., 0]
    low = np.any(np.isfinite(floor) & (roof < support[..., None, None] + height + _F32_CLEARANCE), axis=(-2, -1))
    solid = np.any(~np.isfinite(floor) & near, axis=(-2, -1))
    ok = ~solid & ~wall & ~low & np.all(inside | ~near, axis=(-2, -1))
    return ok, support


def _move_by_np(  # noqa: PLR0917
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    origin: npt.NDArray[np.float32],
    start: npt.NDArray[np.float32],
    delta: npt.NDArray[np.float32],
    height: np.float32,
) -> npt.NDArray[np.float32]:
    """Vectorized pure-NumPy float32 counterpart of ``hullfield._move_by``."""
    n = int(start.shape[0])
    s_xy = start[:, :2]
    tries = np.empty((n, 4 + len(_F32_PARTS), 2), dtype=np.float32)
    tries[:, 0, :] = s_xy + delta
    tries[:, 1, 0] = s_xy[:, 0] + delta[:, 0]
    tries[:, 1, 1] = s_xy[:, 1]
    tries[:, 2, 0] = s_xy[:, 0]
    tries[:, 2, 1] = s_xy[:, 1] + delta[:, 1]
    for k, part in enumerate(_F32_PARTS):
        tries[:, 3 + k, :] = s_xy + delta * part
    tries[:, -1, :] = s_xy
    ok, floor = _fits_np(floors, free, origin, start[:, 2:3], tries, height, _F32_STEP)
    moves = np.any(tries != s_xy[:, None, :], axis=-1)
    moves[:, -1] = True
    stuck = ~ok[:, -1]
    ok = ok & moves
    ok[:, 0] = ok[:, 0] | stuck
    pick = np.argmax(ok, axis=-1)
    rows = np.arange(n)
    ok_pick = ok[rows, pick]
    xy = np.where(ok_pick[:, None], tries[rows, pick], s_xy)
    floor_pick = floor[rows, pick]
    z = np.where(ok_pick & np.isfinite(floor_pick), floor_pick, start[:, 2])
    return np.concatenate([xy, z[:, None]], axis=-1)


def _finish_links_np(
    hf_floors: npt.NDArray[np.float32],
    hf_free: npt.NDArray[np.float32],
    hf_origin: npt.NDArray[np.float32],
    there: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
) -> npt.NDArray[np.bool_]:
    """Evaluate the end-of-walk arrival and storey-height check for completed links."""
    _, settled = _fits_np(hf_floors, hf_free, hf_origin, ends[:, 2], ends[:, :2], _F32_STAND, _F32_STEP)
    level = np.where(np.isfinite(settled), settled, ends[:, 2])
    close = np.linalg.norm((there - ends)[:, :2], axis=-1) <= _F32_CELL
    return close & (np.abs(there[:, 2] - level) <= _F32_STEP)


def _filter_links_cpu_np(  # noqa: PLR0917
    hf_floors: npt.NDArray[np.float32],
    hf_free: npt.NDArray[np.float32],
    hf_origin: npt.NDArray[np.float32],
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    moves_all: npt.NDArray[np.int32],
) -> npt.NDArray[np.bool_]:
    """Vectorized pure-NumPy CPU link-passability evaluator with per-stride active compaction."""
    total = int(starts.shape[0])
    passed_all = np.zeros((total,), dtype=np.bool_)
    for first in range(0, total, _LINK_PASS_CHUNK):
        last = min(total, first + _LINK_PASS_CHUNK)
        s_chunk, e_chunk, m_chunk = starts[first:last], ends[first:last], moves_all[first:last]

        start_ok, _ = _fits_np(hf_floors, hf_free, hf_origin, s_chunk[:, 2], s_chunk[:, :2], _F32_STAND, _F32_STEP)
        active = np.flatnonzero(start_ok)
        if not active.size:
            continue
        here = s_chunk[active].copy()
        target_end = e_chunk[active]
        rem_moves = m_chunk[active]

        zero_done = rem_moves <= 0
        if np.any(zero_done):
            passed_all[first + active[zero_done]] = _finish_links_np(
                hf_floors, hf_free, hf_origin, here[zero_done], target_end[zero_done]
            )
            keep_m = ~zero_done
            active, here, target_end, rem_moves = (
                active[keep_m],
                here[keep_m],
                target_end[keep_m],
                rem_moves[keep_m],
            )

        step = 0
        while active.size:
            offset = target_end[:, :2] - here[:, :2]
            distance = np.linalg.norm(offset, axis=-1).astype(np.float32, copy=False)
            scale = np.minimum(_F32_ONE, _F32_STRIDE / np.maximum(distance, _F32_EPS))
            delta = (here[:, :2] + offset * scale[:, None]) - here[:, :2]
            moved = _move_by_np(hf_floors, hf_free, hf_origin, here, delta, _F32_STAND)
            fits, _ = _fits_np(hf_floors, hf_free, hf_origin, moved[:, 2], moved[:, :2], _F32_STAND, _F32_ZERO)
            good = fits & ((here[:, 2] - moved[:, 2]) < _F32_FATAL_DROP)
            step += 1

            done_mask = good & (step >= rem_moves)
            if np.any(done_mask):
                passed_all[first + active[done_mask]] = _finish_links_np(
                    hf_floors, hf_free, hf_origin, moved[done_mask], target_end[done_mask]
                )

            cont_mask = good & (step < rem_moves)
            active, here, target_end, rem_moves = (
                active[cont_mask],
                moved[cont_mask],
                target_end[cont_mask],
                rem_moves[cont_mask],
            )

    return passed_all


def _filter_hull_passable_links(
    centers: npt.NDArray[np.float32],
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
    edge_flags: npt.NDArray[np.int16],
    *,
    ladder_flag: int,
    floor_grid: npt.NDArray[np.float32] | None,
    free_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32],
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
) -> npt.NDArray[np.bool_]:
    """Return boolean mask keeping ladder edges and non-ladder edges passed by ``hullfield.link_passable``."""
    num_edges = int(edge_src.size)
    if (
        num_edges == 0
        or centers.shape[0] == 0
        or floor_grid is None
        or free_grid is None
        or floor_grid.ndim != 3
        or floor_grid.size == 0
        or not math.isclose(cell_size, CELL, rel_tol=0.0, abs_tol=1e-6)
    ):
        return np.ones((num_edges,), dtype=np.bool_)

    keep = np.ones((num_edges,), dtype=np.bool_)
    is_ladder = (edge_flags & np.int16(ladder_flag)) != 0
    non_ladder = np.flatnonzero(~is_ladder)
    if non_ladder.size == 0:
        return keep

    hf_floors = np.where(np.isfinite(floor_grid), floor_grid, np.float32(-np.inf)).transpose(1, 2, 0)
    hf_free = np.where(np.isfinite(free_grid), free_grid, np.float32(0.0)).transpose(1, 2, 0)
    # Align hullfield grid points (origin + i * CELL) with floor_grid cell centers
    # (raw_origin - shift + (i + 0.5) * CELL).
    hf_origin = (origin_xy[:2] - origin_shift[:2] + np.float32(0.5 * cell_size)).astype(np.float32)

    starts = centers[edge_src[non_ladder]].astype(np.float32, copy=False)
    ends = centers[edge_dst[non_ladder]].astype(np.float32, copy=False)
    dist_xy = np.linalg.norm(ends[:, :2] - starts[:, :2], axis=1)
    moves_all = np.maximum(
        (_LINK_PASS_SLACK * np.ceil(dist_xy / float(STRIDE)) + 2).astype(np.int32),
        np.int32(2),
    )

    if jax.default_backend() == "cpu":
        passed_all = _filter_links_cpu_np(hf_floors, hf_free, hf_origin, starts, ends, moves_all)
    else:
        passed_all = _filter_links_jax(hf_floors, hf_free, hf_origin, starts, ends, moves_all)

    keep[non_ladder] = passed_all
    return keep


def _insert_floor_patch(
    layers: npt.NDArray[np.float32],
    z_patch: npt.NDArray[np.float32],
    *,
    ix0: int,
    ix1: int,
    iy0: int,
    iy1: int,
) -> None:
    """Insert ``z_patch`` heights into ``layers[:, ix0:ix1, iy0:iy1]`` keeping sorted storeys.

    Heights within ``FLOOR_LAYER_MERGE_Z`` of an existing finite layer merge into the
    closest layer (taking the minimum elevation). Otherwise they occupy the first empty
    (``NaN``) slot and layers are re-sorted ascending with ``NaN`` entries last.
    """
    sub = layers[:, ix0:ix1, iy0:iy1]
    finite_z = np.isfinite(z_patch)
    if not bool(np.any(finite_z)):
        return

    n_layers = sub.shape[0]
    finite_sub = np.isfinite(sub)
    dist = np.where(finite_sub & finite_z[None, :, :], np.abs(sub - z_patch[None, :, :]), np.float32(np.inf))
    best_l = np.argmin(dist, axis=0)
    best_d = np.take_along_axis(dist, best_l[None, :, :], axis=0)[0]
    should_merge = finite_z & (best_d < np.float32(FLOOR_LAYER_MERGE_Z))
    for k in range(n_layers):
        m = should_merge & (best_l == k)
        if bool(np.any(m)):
            sub[k] = np.where(m, np.minimum(sub[k], z_patch), sub[k])

    need_new = finite_z & (~should_merge)
    if not bool(np.any(need_new)):
        return
    has_empty = np.any(~finite_sub, axis=0)
    first_empty = np.argmax(~finite_sub, axis=0)
    insert_mask = need_new & has_empty
    if bool(np.any(insert_mask)):
        for k in range(n_layers):
            m = insert_mask & (first_empty == k)
            if bool(np.any(m)):
                sub[k] = np.where(m, z_patch, sub[k])
        sub[:] = np.sort(sub, axis=0)


def _fit_area_plane(
    area: SimArea,
) -> tuple[float, float, float, float, float, tuple[float, float, float] | None]:
    """Return ``(z_min, z_max, z_mean, mx, my, coeffs)`` for evaluating elevation on ``area``."""
    c_xs = np.asarray([float(c[0]) for c in area.corners], dtype=np.float64)
    c_ys = np.asarray([float(c[1]) for c in area.corners], dtype=np.float64)
    c_zs = np.asarray([float(c[2]) for c in area.corners], dtype=np.float64)
    z_min, z_max, z_mean = float(np.min(c_zs)), float(np.max(c_zs)), float(np.mean(c_zs))
    mx = float(np.mean(c_xs))
    my = float(np.mean(c_ys))
    coeffs: tuple[float, float, float] | None = None
    if c_xs.size >= 3:
        design = np.column_stack([c_xs - mx, c_ys - my, np.ones_like(c_xs)])
        solved, _, rank, _ = np.linalg.lstsq(design, c_zs, rcond=None)
        if rank >= 3:
            coeffs = (float(solved[0]), float(solved[1]), float(solved[2]))
    return z_min, z_max, z_mean, mx, my, coeffs


def _eval_area_z(area: SimArea, x: float, y: float) -> float:
    """Evaluate clamped planar elevation of ``area`` at world ``(x, y)``."""
    z_min, z_max, z_mean, mx, my, coeffs = _fit_area_plane(area)
    if coeffs is None:
        return z_mean
    raw = coeffs[0] * (x - mx) + coeffs[1] * (y - my) + coeffs[2]
    return float(max(z_min, min(z_max, raw)))


def _area_bounds_xy(area: SimArea) -> tuple[float, float, float, float]:
    xs = [float(c[0]) for c in area.corners]
    ys = [float(c[1]) for c in area.corners]
    return min(xs), min(ys), max(xs), max(ys)


def _stamp_box_floor(
    layers: npt.NDArray[np.float32],
    walkable: npt.NDArray[np.bool_],
    *,
    cx: float,
    cy: float,
    z: float,
    min_x: float,
    min_y: float,
    cell_size: float,
    half_width: float = HULL_HALF_WIDTH,
) -> None:
    """Stamp an axis-aligned walkable square centered at ``(cx, cy)`` at elevation ``z``."""
    _, nx, ny = layers.shape
    ix0 = max(0, min(nx - 1, math.floor((cx - half_width - min_x) / cell_size)))
    ix1 = max(ix0 + 1, min(nx, math.ceil((cx + half_width - min_x) / cell_size)))
    iy0 = max(0, min(ny - 1, math.floor((cy - half_width - min_y) / cell_size)))
    iy1 = max(iy0 + 1, min(ny, math.ceil((cy + half_width - min_y) / cell_size)))
    walkable[ix0:ix1, iy0:iy1] = True
    patch = np.full((ix1 - ix0, iy1 - iy0), np.float32(z), dtype=np.float32)
    _insert_floor_patch(layers, patch, ix0=ix0, ix1=ix1, iy0=iy0, iy1=iy1)


def _rasterize_link_strip(
    layers: npt.NDArray[np.float32],
    walkable: npt.NDArray[np.bool_],
    *,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    min_x: float,
    min_y: float,
    cell_size: float,
) -> None:
    """Rasterize one linearly interpolated walkable strip swept by ``±HULL_HALF_WIDTH``."""
    p0x, p0y, z0 = p0
    p1x, p1y, z1 = p1
    vx, vy = p1x - p0x, p1y - p0y
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-6:
        return
    _, nx, ny = layers.shape
    reach = float(HULL_HALF_WIDTH) + 0.5 * float(cell_size)
    ix0 = max(0, min(nx - 1, math.floor((min(p0x, p1x) - reach - min_x) / cell_size)))
    ix1 = max(ix0 + 1, min(nx, math.ceil((max(p0x, p1x) + reach - min_x) / cell_size)))
    iy0 = max(0, min(ny - 1, math.floor((min(p0y, p1y) - reach - min_y) / cell_size)))
    iy1 = max(iy0 + 1, min(ny, math.ceil((max(p0y, p1y) + reach - min_y) / cell_size)))

    cell_x = (min_x + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * cell_size)[:, None]
    cell_y = (min_y + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * cell_size)[None, :]
    t = np.clip(((cell_x - p0x) * vx + (cell_y - p0y) * vy) / seg_len_sq, 0.0, 1.0)
    covered = (np.abs(cell_x - (p0x + t * vx)) <= reach) & (np.abs(cell_y - (p0y + t * vy)) <= reach)
    if not bool(np.any(covered)):
        return
    z_patch = np.where(covered, (z0 + t * (z1 - z0)).astype(np.float32), np.float32(np.nan)).astype(np.float32)
    walkable[ix0:ix1, iy0:iy1] |= covered
    _insert_floor_patch(layers, z_patch, ix0=ix0, ix1=ix1, iy0=iy0, iy1=iy1)


def _bridge_open_nav_links(
    layers: npt.NDArray[np.float32],
    walkable: npt.NDArray[np.bool_],
    areas: Sequence[SimArea],
    edges: Sequence[SimEdge],
    blocked_links: frozenset[tuple[int, int]],
    *,
    min_x: float,
    min_y: float,
    cell_size: float,
) -> None:
    """Rasterize walkable floor strips across gaps between open linked nav areas."""
    if not edges or not areas:
        return
    area_by_id = {area.id: area for area in areas}
    bounds_by_id = {area.id: _area_bounds_xy(area) for area in areas}
    bridged_pairs: set[tuple[int, int]] = set()

    for edge in edges:
        if (edge.kind != "ladder" and (edge.source, edge.target) in blocked_links) or edge.source == edge.target:
            continue
        src = area_by_id.get(edge.source)
        dst = area_by_id.get(edge.target)
        if src is None or dst is None:
            continue
        pair = (min(edge.source, edge.target), max(edge.source, edge.target))
        if pair in bridged_pairs:
            continue
        bridged_pairs.add(pair)

        sx0, sy0, sx1, sy1 = bounds_by_id[edge.source]
        dx0, dy0, dx1, dy1 = bounds_by_id[edge.target]
        p0x = max(sx0, min(sx1, float(dst.center[0])))
        p0y = max(sy0, min(sy1, float(dst.center[1])))
        p1x = max(dx0, min(dx1, p0x))
        p1y = max(dy0, min(dy1, p0y))
        _rasterize_link_strip(
            layers,
            walkable,
            p0=(p0x, p0y, _eval_area_z(src, p0x, p0y)),
            p1=(p1x, p1y, _eval_area_z(dst, p1x, p1y)),
            min_x=min_x,
            min_y=min_y,
            cell_size=cell_size,
        )


def _extract_hull_grids_with_free(
    hull_field: HullField,
    cell_size: float = CELL,
) -> tuple[
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Derive stand/crouch walkability masks, multi-floor height + free-height grids, and origin from ``HullField``.

    Preserves raw obstacle-space cells from ``HullField`` without dilation because
    ``HullField`` stores raw obstacle geometry and applies ``±HULL_HALF_WIDTH`` at move time.
    Returns ``floor_grid`` and ``free_grid`` of shape ``(MAX_FLOOR_LAYERS, nx, ny)`` with
    distinct floor heights sorted ascending per cell (merging surfaces within
    ``FLOOR_LAYER_MERGE_Z``) and unused slots padded with ``NaN``.
    """
    floors = np.asarray(hull_field.floors, dtype=np.float32)
    free = np.asarray(hull_field.free, dtype=np.float32)
    nx, ny = int(floors.shape[0]), int(floors.shape[1])
    finite_floor = np.isfinite(floors)
    stand_ok_layer = finite_floor & (free >= np.float32(_STAND_CLEARANCE))
    crouch_ok_layer = finite_floor & (free >= np.float32(_CROUCH_CLEARANCE))

    walkable_stand = np.any(stand_ok_layer, axis=-1)
    walkable_crouch = np.any(crouch_ok_layer, axis=-1)

    floor_grid = np.full((MAX_FLOOR_LAYERS, nx, ny), np.float32(np.nan), dtype=np.float32)
    free_grid = np.full((MAX_FLOOR_LAYERS, nx, ny), np.float32(np.nan), dtype=np.float32)
    if floors.ndim >= 3 and floors.shape[-1] > 0:
        cand = np.where(crouch_ok_layer, floors, np.float32(np.inf))
        order = np.argsort(cand, axis=-1)
        cand_sorted = np.take_along_axis(cand, order, axis=-1)
        free_sorted = np.take_along_axis(free, order, axis=-1)
        n_in = int(cand_sorted.shape[-1])
        first = cand_sorted[..., 0]
        has_first = np.isfinite(first)
        floor_grid[0] = np.where(has_first, first, np.float32(np.nan))
        free_grid[0] = np.where(has_first, free_sorted[..., 0], np.float32(np.nan))
        last_kept = np.where(has_first, first, np.float32(-np.inf))
        write_idx = np.where(has_first, np.int32(1), np.int32(0))
        for k in range(1, n_in):
            val = cand_sorted[..., k]
            fval = free_sorted[..., k]
            valid_k = np.isfinite(val)
            distinct = valid_k & ((val - last_kept) >= np.float32(FLOOR_LAYER_MERGE_Z))
            merged = valid_k & (~distinct) & (write_idx > 0)
            for dst_l in range(MAX_FLOOR_LAYERS):
                if dst_l >= 1:
                    slot_mask = distinct & (write_idx == dst_l)
                    floor_grid[dst_l] = np.where(slot_mask, val, floor_grid[dst_l])
                    free_grid[dst_l] = np.where(slot_mask, fval, free_grid[dst_l])
                merge_mask = merged & ((write_idx - 1) == dst_l)
                free_grid[dst_l] = np.where(merge_mask, np.maximum(free_grid[dst_l], fval), free_grid[dst_l])
            last_kept = np.where(distinct, val, last_kept)
            write_idx = np.where(distinct, np.minimum(write_idx + 1, MAX_FLOOR_LAYERS), write_idx)

    raw_origin = np.asarray(hull_field.origin, dtype=np.float32).reshape(-1)
    origin_xy = raw_origin[:2].copy() if raw_origin.size >= 2 else np.zeros((2,), dtype=np.float32)
    return walkable_stand, walkable_crouch, floor_grid, free_grid, origin_xy


def _extract_hull_grids(
    hull_field: HullField,
    cell_size: float = CELL,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Derive stand/crouch walkability masks, multi-floor height grid, and world origin from ``HullField``."""
    walk_stand, walk_crouch, floor_grid, _free_grid, origin_xy = _extract_hull_grids_with_free(
        hull_field, cell_size=cell_size
    )
    return walk_stand, walk_crouch, floor_grid, origin_xy


def _rasterize_areas_grid(
    areas: Sequence[SimArea],
    cell_size: float,
    *,
    edges: Sequence[SimEdge] = (),
    blocked_links: frozenset[tuple[int, int]] = frozenset(),
    extra_points: Sequence[tuple[float, float, float]] = (),
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Rasterize nav area rectangles into a multi-floor grid when no ``HullField`` is present.

    Expands each nav area outward by ``HULL_HALF_WIDTH`` on all four sides because nav
    tiles already encode player-center C-space; this prevents double-erosion under
    ``movement.py``'s ``±HULL_HALF_WIDTH`` footprint checks. Preserves up to
    ``MAX_FLOOR_LAYERS`` distinct storeys per cell (merging surfaces within
    ``FLOOR_LAYER_MERGE_Z``) and bridges open nav links across gaps wider than ``2 * HULL_HALF_WIDTH``.
    """
    if not areas:
        empty_mask = np.ones((16, 16), dtype=np.bool_)
        empty_floor = np.full((MAX_FLOOR_LAYERS, 16, 16), np.float32(np.nan), dtype=np.float32)
        empty_floor[0] = np.float32(0.0)
        return empty_mask, empty_mask.copy(), empty_floor, np.zeros((2,), dtype=np.float32)

    xs = [float(c[0]) for a in areas for c in a.corners]
    ys = [float(c[1]) for a in areas for c in a.corners]
    pad_cells = max(_FALLBACK_BORDER_CELLS, math.ceil(HULL_HALF_WIDTH / cell_size) + 2)
    pad = float(pad_cells) * float(cell_size)
    min_x = min(xs) - pad
    min_y = min(ys) - pad
    max_x = max(xs) + pad
    max_y = max(ys) + pad

    nx = max(4, math.ceil((max_x - min_x) / cell_size))
    ny = max(4, math.ceil((max_y - min_y) / cell_size))
    walkable = np.zeros((nx, ny), dtype=np.bool_)
    floor_grid = np.full((MAX_FLOOR_LAYERS, nx, ny), np.float32(np.nan), dtype=np.float32)

    for area in areas:
        ax0, ay0, ax1, ay1 = _area_bounds_xy(area)
        ax0 -= HULL_HALF_WIDTH
        ax1 += HULL_HALF_WIDTH
        ay0 -= HULL_HALF_WIDTH
        ay1 += HULL_HALF_WIDTH
        z_min, z_max, z_mean, mx, my, coeffs = _fit_area_plane(area)

        ix0 = max(0, min(nx - 1, math.floor((ax0 - min_x) / cell_size)))
        ix1 = max(ix0 + 1, min(nx, math.ceil((ax1 - min_x) / cell_size)))
        iy0 = max(0, min(ny - 1, math.floor((ay0 - min_y) / cell_size)))
        iy1 = max(iy0 + 1, min(ny, math.ceil((ay1 - min_y) / cell_size)))

        cell_x = min_x + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * cell_size
        cell_y = min_y + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * cell_size
        z_cell = np.full((ix1 - ix0, iy1 - iy0), np.float32(z_mean), dtype=np.float32)
        if coeffs is not None:
            z_raw = coeffs[0] * (cell_x[:, None] - mx) + coeffs[1] * (cell_y[None, :] - my) + coeffs[2]
            z_cell = np.clip(z_raw, z_min, z_max).astype(np.float32)

        walkable[ix0:ix1, iy0:iy1] = True
        _insert_floor_patch(floor_grid, z_cell, ix0=ix0, ix1=ix1, iy0=iy0, iy1=iy1)

    _bridge_open_nav_links(
        floor_grid,
        walkable,
        areas,
        edges,
        blocked_links,
        min_x=min_x,
        min_y=min_y,
        cell_size=cell_size,
    )

    for px, py, pz in extra_points:
        ix = math.floor((float(px) - min_x) / cell_size)
        iy = math.floor((float(py) - min_y) / cell_size)
        if 0 <= ix < nx and 0 <= iy < ny:
            col = floor_grid[:, ix, iy]
            finite_col = np.isfinite(col)
            if not bool(np.any(finite_col & (np.abs(col - np.float32(pz)) < np.float32(_STOREY_MATCH_TOL_Z)))):
                _stamp_box_floor(
                    floor_grid,
                    walkable,
                    cx=float(px),
                    cy=float(py),
                    z=float(pz),
                    min_x=min_x,
                    min_y=min_y,
                    cell_size=cell_size,
                )

    origin_xy = np.asarray([min_x, min_y], dtype=np.float32)
    return walkable, walkable.copy(), floor_grid, origin_xy


def _build_cover_flags(
    walkable: npt.NDArray[np.bool_],
    sight_field: SightField | None,
) -> npt.NDArray[np.bool_]:
    """Identify low-cover or wall-adjacent cells aligned with ``walkable`` shape ``(W, H)``."""
    w, h = walkable.shape
    if sight_field is not None:
        solid = np.asarray(sight_field.solid)
        if solid.ndim == 3 and solid.shape[0] > 0 and solid.shape[1] > 0 and solid.shape[2] > 0:
            n_words = int(solid.shape[2])
            low_box = max(0, min(n_words * 32 - 1, int(_LOW_COVER_MAX_Z / SIGHT_RISE)))
            eye_box = max(0, min(n_words * 32 - 1, int(_LOW_COVER_EYE_Z / SIGHT_RISE)))
            low_word, low_bit = divmod(low_box, 32)
            eye_word, eye_bit = divmod(eye_box, 32)
            # Any solid box at or below low-cover height.
            low_solid = np.zeros((solid.shape[0], solid.shape[1]), dtype=np.bool_)
            for word_idx in range(low_word):
                low_solid |= solid[:, :, word_idx] != np.uint32(0)
            low_mask = np.uint32(0xFFFFFFFF) if low_bit >= 31 else np.uint32((1 << (low_bit + 1)) - 1)
            low_solid |= (solid[:, :, low_word] & low_mask) != np.uint32(0)
            # Open at standing eye height.
            eye_solid = ((solid[:, :, eye_word] >> np.uint32(eye_bit)) & np.uint32(1)) != np.uint32(0)
            raw_cover = low_solid & (~eye_solid)
            if raw_cover.shape == (w, h):
                return np.asarray(raw_cover, dtype=np.bool_)
            # Nearest-neighbor resample from SightField grid onto HullField grid.
            sx = np.clip((np.arange(w) * raw_cover.shape[0]) // w, 0, raw_cover.shape[0] - 1)
            sy = np.clip((np.arange(h) * raw_cover.shape[1]) // h, 0, raw_cover.shape[1] - 1)
            return np.asarray(raw_cover[sx[:, None], sy[None, :]], dtype=np.bool_)

    # Fallback: walkable cells directly adjacent (4-connected) to any solid wall cell.
    solid_mask = ~walkable
    adj = np.zeros_like(walkable)
    if w > 1:
        adj[1:, :] |= solid_mask[:-1, :]
        adj[:-1, :] |= solid_mask[1:, :]
    if h > 1:
        adj[:, 1:] |= solid_mask[:, :-1]
        adj[:, :-1] |= solid_mask[:, 1:]
    return np.asarray(walkable & adj, dtype=np.bool_)


def _walkable_mask_for_local_points(
    pts_local: npt.NDArray[np.float32],
    floor_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
) -> npt.NDArray[np.bool_]:
    """Return boolean mask marking shifted XY points that land on finite ``floor_grid`` cells.

    Supports both 2D ``(W, H)`` and 3D ``(L, W, H)`` multi-floor grids.
    """
    n = int(pts_local.shape[0])
    if n == 0 or floor_grid is None or floor_grid.ndim not in (2, 3) or floor_grid.size == 0 or cell_size <= 0.0:
        return np.zeros((n,), dtype=np.bool_)
    w, h = int(floor_grid.shape[-2]), int(floor_grid.shape[-1])
    ox = float(origin_xy[0]) if origin_xy is not None and origin_xy.size >= 2 else 0.0
    oy = float(origin_xy[1]) if origin_xy is not None and origin_xy.size >= 2 else 0.0
    sx, sy = float(origin_shift[0]), float(origin_shift[1])
    ix = np.floor((pts_local[:, 0].astype(np.float64) + sx - ox) / cell_size).astype(np.int32)
    iy = np.floor((pts_local[:, 1].astype(np.float64) + sy - oy) / cell_size).astype(np.int32)
    in_bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    safe_ix = np.clip(ix, 0, w - 1)
    safe_iy = np.clip(iy, 0, h - 1)
    if floor_grid.ndim == 3:
        vals = floor_grid[:, safe_ix, safe_iy]
        has_floor = np.any(np.isfinite(vals), axis=0)
        return in_bounds & has_floor
    return in_bounds & np.isfinite(floor_grid[safe_ix, safe_iy])


def _closest_walkable_to(
    candidates: npt.NDArray[np.float32],
    ref: npt.NDArray[np.float32],
    *,
    floor_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
) -> npt.NDArray[np.float32] | None:
    if candidates.shape[0] == 0:
        return None
    walk_ok = _walkable_mask_for_local_points(candidates, floor_grid, origin_xy, origin_shift, cell_size)
    if not np.any(walk_ok):
        return None
    valid_pts = candidates[walk_ok]
    d2 = np.sum((valid_pts - ref[None, :]) ** 2, axis=-1)
    return np.asarray(valid_pts[int(np.argmin(d2))], dtype=np.float32)


def _snap_local_point_to_floor(
    x: float,
    y: float,
    z: float,
    *,
    floor_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
) -> tuple[bool, float]:
    """Snap local ``(x, y, z)`` onto the closest matching walkable storey in ``floor_grid``.

    Returns ``(matched, snapped_z)``. Never snaps upward onto a roof
    (``> z + SPAWN_FLOOR_MAX_ABOVE_Z``) or downward into a distant storey / void
    (``< z - SPAWN_FLOOR_MAX_BELOW_Z``).
    """
    if floor_grid is None or floor_grid.ndim not in (2, 3) or floor_grid.size == 0 or cell_size <= 0.0:
        return False, float(z)
    w, h = int(floor_grid.shape[-2]), int(floor_grid.shape[-1])
    ox = float(origin_xy[0]) if origin_xy is not None and origin_xy.size >= 2 else 0.0
    oy = float(origin_xy[1]) if origin_xy is not None and origin_xy.size >= 2 else 0.0
    sx, sy = float(origin_shift[0]), float(origin_shift[1])
    ix = math.floor((float(x) + sx - ox) / cell_size)
    iy = math.floor((float(y) + sy - oy) / cell_size)
    if ix < 0 or ix >= w or iy < 0 or iy >= h:
        return False, float(z)
    lo_z = float(z) - SPAWN_FLOOR_MAX_BELOW_Z
    hi_z = float(z) + SPAWN_FLOOR_MAX_ABOVE_Z
    col = np.asarray([floor_grid[ix, iy]], dtype=np.float32) if floor_grid.ndim == 2 else floor_grid[:, ix, iy]
    finite = col[np.isfinite(col)]
    in_band = finite[(finite >= np.float32(lo_z)) & (finite <= np.float32(hi_z))]
    if in_band.size == 0:
        return False, float(z)
    best_idx = int(np.argmin(np.abs(in_band - np.float32(z))))
    return True, float(in_band[best_idx])


def _cell_standable_floor_in_band(
    floor_grid: npt.NDArray[np.float32],
    free_grid: npt.NDArray[np.float32] | None,
    ix: int,
    iy: int,
    *,
    lo_z: float,
    hi_z: float,
    min_floor_z: float | None = None,
    max_floor_z: float | None = None,
    ref_z: float | None = None,
    body_height: float = _STAND_CLEARANCE,
) -> float | None:
    """Return the highest finite floor in ``[lo_z, hi_z]`` with standing headroom at cell ``(ix, iy)``."""
    col_f = floor_grid[:, ix, iy]
    valid = np.isfinite(col_f) & (col_f >= np.float32(lo_z)) & (col_f <= np.float32(hi_z))
    if min_floor_z is not None:
        valid = valid & (col_f >= np.float32(min_floor_z))
    if max_floor_z is not None:
        valid = valid & (col_f <= np.float32(max_floor_z))
    if free_grid is not None:
        col_fr = free_grid[:, ix, iy]
        base_z = col_f if ref_z is None else np.maximum(np.float32(ref_z), col_f)
        valid = valid & np.isfinite(col_fr) & ((col_f + col_fr) >= (base_z + np.float32(body_height)))
    if not bool(np.any(valid)):
        return None
    return float(np.max(col_f[valid]))


def _bfs_same_room_candidates_np(
    x: float,
    y: float,
    *,
    floor_grid: npt.NDArray[np.float32],
    free_grid: npt.NDArray[np.float32] | None,
    ox: float,
    oy: float,
    cell_size: float,
    max_radius: float,
    lo_z: float,
    hi_z: float,
) -> list[tuple[float, float, float]]:
    """Collect ``(dist2, px, py)`` cells reachable via a continuous walkable same-storey path within ``max_radius``."""
    grid_w, grid_h = int(floor_grid.shape[1]), int(floor_grid.shape[2])
    cx0 = math.floor((x - ox) / cell_size)
    cy0 = math.floor((y - oy) / cell_size)
    max_r2 = max_radius * max_radius + 1e-6

    # Seed from the starting cell if standable; otherwise allow a 1-cell 8-neighborhood seed so a
    # point on a narrow prop/pillar can step off into the surrounding room without crossing thick walls.
    visited: dict[tuple[int, int], float] = {}
    queue: deque[tuple[int, int, float]] = deque()
    if 0 <= cx0 < grid_w and 0 <= cy0 < grid_h:
        z0 = _cell_standable_floor_in_band(floor_grid, free_grid, cx0, cy0, lo_z=lo_z, hi_z=hi_z)
        if z0 is not None:
            visited[(cx0, cy0)] = z0
            queue.append((cx0, cy0, z0))
    if not queue:
        ring1 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        for ddx_i, ddy_i in ring1:
            nx_i, ny_i = cx0 + ddx_i, cy0 + ddy_i
            if not (0 <= nx_i < grid_w and 0 <= ny_i < grid_h):
                continue
            zn = _cell_standable_floor_in_band(floor_grid, free_grid, nx_i, ny_i, lo_z=lo_z, hi_z=hi_z)
            if zn is not None:
                visited[(nx_i, ny_i)] = zn
                queue.append((nx_i, ny_i, zn))

    candidates: list[tuple[float, float, float]] = []
    step_limit = float(STEP_HEIGHT)
    while queue:
        ux, uy, zu = queue.popleft()
        px, py = ox + (ux + 0.5) * cell_size, oy + (uy + 0.5) * cell_size
        d2 = (px - x) ** 2 + (py - y) ** 2
        if d2 <= max_r2:
            candidates.append((d2, px, py))
        for ddx_i, ddy_i in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            vx, vy = ux + ddx_i, uy + ddy_i
            if (vx, vy) in visited or not (0 <= vx < grid_w and 0 <= vy < grid_h):
                continue
            vpx, vpy = ox + (vx + 0.5) * cell_size, oy + (vy + 0.5) * cell_size
            if (vpx - x) ** 2 + (vpy - y) ** 2 > max_r2:
                continue
            zv = _cell_standable_floor_in_band(
                floor_grid,
                free_grid,
                vx,
                vy,
                lo_z=lo_z,
                hi_z=hi_z,
                min_floor_z=zu - step_limit,
                max_floor_z=zu + step_limit,
                ref_z=zu,
            )
            if zv is not None:
                visited[(vx, vy)] = zv
                queue.append((vx, vy, zv))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates


def _hullfield_footprint_fits_np(
    x: float,
    y: float,
    z: float,
    *,
    floor_grid: npt.NDArray[np.float32],
    free_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
    body_radius: float = HULL_HALF_WIDTH,
    body_height: float = _STAND_CLEARANCE,
    max_step_up: float = STEP_HEIGHT,
) -> tuple[bool, float]:
    """Check whether a standing hull at local ``(x, y, z)`` fits under ``_sample_hullfield_floor`` semantics."""
    if floor_grid.ndim != 3 or floor_grid.size == 0 or cell_size <= 0.0:
        return False, float(z)
    grid_w, grid_h = int(floor_grid.shape[1]), int(floor_grid.shape[2])
    ox = (float(origin_xy[0]) if origin_xy is not None and origin_xy.size >= 2 else 0.0) - float(origin_shift[0])
    oy = (float(origin_xy[1]) if origin_xy is not None and origin_xy.size >= 2 else 0.0) - float(origin_shift[1])
    inv_cell = 1.0 / float(cell_size)
    r = float(body_radius)
    span = max(1, round(2.0 * r / float(cell_size)) + 1)

    base_x = math.floor((float(x) - r - ox) * inv_cell - 0.5) + 1
    base_y = math.floor((float(y) - r - oy) * inv_cell - 0.5) + 1
    gx_vals = [base_x + k for k in range(span) if ox + (base_x + k + 0.5) * cell_size <= float(x) + r]
    gy_vals = [base_y + k for k in range(span) if oy + (base_y + k + 0.5) * cell_size <= float(y) + r]
    if not gx_vals or not gy_vals:
        return False, float(z)
    if gx_vals[0] < 0 or gx_vals[-1] >= grid_w or gy_vals[0] < 0 or gy_vals[-1] >= grid_h:
        return False, float(z)

    gx_arr = np.asarray(gx_vals, dtype=np.int32)
    gy_arr = np.asarray(gy_vals, dtype=np.int32)
    sub_f = floor_grid[:, gx_arr[:, None], gy_arr[None, :]]  # (L, nx, ny)
    limit_z = np.float32(float(z) + float(max_step_up))
    reachable = np.isfinite(sub_f) & (sub_f <= limit_z)
    if free_grid is not None:
        sub_fr = free_grid[:, gx_arr[:, None], gy_arr[None, :]]
        clears = np.isfinite(sub_fr) & (
            (sub_f + sub_fr) >= (np.maximum(np.float32(z), sub_f) + np.float32(body_height))
        )
        reachable = reachable & clears
    point_floor = np.max(np.where(reachable, sub_f, np.float32(-np.inf)), axis=0)
    if not bool(np.all(np.isfinite(point_floor))):
        return False, float(z)
    support = float(np.max(point_floor))
    if not math.isfinite(support):
        return False, float(z)
    return True, support


def _hullfield_footprints_fit_batch_np(
    centers: npt.NDArray[np.float32],
    *,
    floor_grid: npt.NDArray[np.float32],
    free_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
    body_radius: float = HULL_HALF_WIDTH,
    body_height: float = _STAND_CLEARANCE,
    max_step_up: float = STEP_HEIGHT,
) -> npt.NDArray[np.bool_]:
    """Vectorized initial standability check matching :func:`_hullfield_footprint_fits_np` bit-exact."""
    n = int(centers.shape[0])
    if n == 0 or floor_grid.ndim != 3 or floor_grid.size == 0 or cell_size <= 0.0:
        return np.zeros((n,), dtype=np.bool_)

    grid_w, grid_h = int(floor_grid.shape[1]), int(floor_grid.shape[2])
    ox = (float(origin_xy[0]) if origin_xy is not None and origin_xy.size >= 2 else 0.0) - float(origin_shift[0])
    oy = (float(origin_xy[1]) if origin_xy is not None and origin_xy.size >= 2 else 0.0) - float(origin_shift[1])
    cs = float(cell_size)
    inv_cell = 1.0 / cs
    r = float(body_radius)
    span = max(1, round(2.0 * r / cs) + 1)

    x = centers[:, 0].astype(np.float64)
    y = centers[:, 1].astype(np.float64)
    z64 = centers[:, 2].astype(np.float64)
    z32 = centers[:, 2].astype(np.float32)

    finite_xy = np.isfinite(x) & np.isfinite(y)
    safe_x = np.where(finite_xy, x, 0.0)
    safe_y = np.where(finite_xy, y, 0.0)

    base_x = np.floor((safe_x - r - ox) * inv_cell - 0.5).astype(np.int64) + 1
    base_y = np.floor((safe_y - r - oy) * inv_cell - 0.5).astype(np.int64) + 1
    offsets = np.arange(span, dtype=np.int64)
    gx = base_x[:, None] + offsets[None, :]  # (N, span)
    gy = base_y[:, None] + offsets[None, :]  # (N, span)

    valid_x = (ox + (gx.astype(np.float64) + 0.5) * cs) <= (safe_x[:, None] + r)
    valid_y = (oy + (gy.astype(np.float64) + 0.5) * cs) <= (safe_y[:, None] + r)

    in_bounds = (
        finite_xy
        & np.any(valid_x, axis=1)
        & np.any(valid_y, axis=1)
        & np.all((~valid_x) | ((gx >= 0) & (gx < grid_w)), axis=1)
        & np.all((~valid_y) | ((gy >= 0) & (gy < grid_h)), axis=1)
    )
    if not bool(np.any(in_bounds)):
        return np.zeros((n,), dtype=np.bool_)

    # Evaluate grid lookups only on in-bounds centers so out-of-bounds areas pay zero memory.
    idx_in = np.flatnonzero(in_bounds)
    gx_in = np.clip(gx[idx_in], 0, grid_w - 1).astype(np.int32)  # (M, span)
    gy_in = np.clip(gy[idx_in], 0, grid_h - 1).astype(np.int32)  # (M, span)

    # floor_grid is (L, W, H); sub_f has shape (L, M, span, span).
    sub_f = floor_grid[:, gx_in[:, :, None], gy_in[:, None, :]]
    limit_z = (z64[idx_in] + float(max_step_up)).astype(np.float32)
    reachable = np.isfinite(sub_f) & (sub_f <= limit_z[None, :, None, None])
    if free_grid is not None:
        sub_fr = free_grid[:, gx_in[:, :, None], gy_in[:, None, :]]
        z_in = z32[idx_in][None, :, None, None]
        clears = np.isfinite(sub_fr) & ((sub_f + sub_fr) >= (np.maximum(z_in, sub_f) + np.float32(body_height)))
        reachable = reachable & clears

    cell_ok = np.any(reachable, axis=0)  # (M, span, span)
    valid_pair = valid_x[idx_in, :, None] & valid_y[idx_in, None, :]
    fits_in = np.all((~valid_pair) | cell_ok, axis=(1, 2))

    out = np.zeros((n,), dtype=np.bool_)
    out[idx_in] = fits_in
    return out


def _snap_point_to_standable_np(
    x: float,
    y: float,
    z: float,
    *,
    floor_grid: npt.NDArray[np.float32] | None,
    free_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
    max_radius: float = _STANDABLE_SNAP_MAX_RADIUS,
    max_below_z: float = _STANDABLE_SNAP_MAX_BELOW_Z,
    max_above_z: float = _STANDABLE_SNAP_MAX_ABOVE_Z,
) -> tuple[bool, float, float, float]:
    """Snap local ``(x, y, z)`` to the nearest standable cell on the same storey and room within ``max_radius``.

    Enforces a same-storey vertical band ``[z - max_below_z, z + max_above_z]`` and requires a
    continuous 4-connected walkable path of standable floor cells (each step ``<= STEP_HEIGHT``)
    from the starting cell so snapping never drops down a storey or jumps across a wall.
    """
    if floor_grid is None or floor_grid.ndim != 3 or floor_grid.size == 0 or cell_size <= 0.0:
        return False, float(x), float(y), float(z)
    lo_z = float(z) - float(max_below_z)
    hi_z = float(z) + float(max_above_z)

    ok0, sup0 = _hullfield_footprint_fits_np(
        x,
        y,
        z,
        floor_grid=floor_grid,
        free_grid=free_grid,
        origin_xy=origin_xy,
        origin_shift=origin_shift,
        cell_size=cell_size,
    )
    if ok0 and lo_z <= sup0 <= hi_z:
        return True, float(x), float(y), float(sup0)

    ox = (float(origin_xy[0]) if origin_xy is not None and origin_xy.size >= 2 else 0.0) - float(origin_shift[0])
    oy = (float(origin_xy[1]) if origin_xy is not None and origin_xy.size >= 2 else 0.0) - float(origin_shift[1])
    candidates = _bfs_same_room_candidates_np(
        float(x),
        float(y),
        floor_grid=floor_grid,
        free_grid=free_grid,
        ox=ox,
        oy=oy,
        cell_size=float(cell_size),
        max_radius=float(max_radius),
        lo_z=lo_z,
        hi_z=hi_z,
    )

    for _, px, py in candidates:
        ok, sup = _hullfield_footprint_fits_np(
            px,
            py,
            z,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if not ok or sup < lo_z or sup > hi_z:
            continue
        ok_settled, sup_settled = _hullfield_footprint_fits_np(
            px,
            py,
            sup,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if ok_settled and lo_z <= sup_settled <= hi_z:
            return True, float(px), float(py), float(sup_settled)
    return False, float(x), float(y), float(z)


def _snap_area_centers_to_standable(
    centers: npt.NDArray[np.float32],
    *,
    floor_grid: npt.NDArray[np.float32] | None,
    free_grid: npt.NDArray[np.float32] | None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
    max_radius: float = _STANDABLE_SNAP_MAX_RADIUS,
) -> npt.NDArray[np.float32]:
    """Snap any non-standable area center in ``centers`` to the nearest standable cell within ``max_radius``.

    Leaves already-standable centers untouched and only modifies centers where a standing hull
    does not fit at the raw nav area center.
    """
    if (
        centers.shape[0] == 0
        or floor_grid is None
        or free_grid is None
        or floor_grid.ndim != 3
        or floor_grid.size == 0
        or cell_size <= 0.0
    ):
        return centers
    out = centers.copy()
    fits = _hullfield_footprints_fit_batch_np(
        out,
        floor_grid=floor_grid,
        free_grid=free_grid,
        origin_xy=origin_xy,
        origin_shift=origin_shift,
        cell_size=cell_size,
    )
    for i in np.flatnonzero(~fits).tolist():
        px, py, pz = float(out[i, 0]), float(out[i, 1]), float(out[i, 2])
        found, sx, sy, sz = _snap_point_to_standable_np(
            px,
            py,
            pz,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
            max_radius=max_radius,
        )
        if found:
            out[i, 0] = np.float32(sx)
            out[i, 1] = np.float32(sy)
            out[i, 2] = np.float32(sz)
    return out


def _footprint_fits_on_floor(
    x: float,
    y: float,
    z: float,
    *,
    floor_grid: npt.NDArray[np.float32] | None,
    free_grid: npt.NDArray[np.float32] | None = None,
    origin_xy: npt.NDArray[np.float32] | None,
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
) -> tuple[bool, float]:
    """Verify standing hull footprint at local ``(x, y, z)`` sits on a matching walkable floor."""
    if floor_grid is not None and free_grid is not None and floor_grid.ndim == 3:
        ok, sup_z = _hullfield_footprint_fits_np(
            x,
            y,
            z,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if not ok:
            return False, float(z)
        lo_z = float(z) - SPAWN_FLOOR_MAX_BELOW_Z
        hi_z = float(z) + SPAWN_FLOOR_MAX_ABOVE_Z
        if sup_z < lo_z or sup_z > hi_z:
            return False, float(z)
        return True, sup_z
    ok_c, floor_z = _snap_local_point_to_floor(
        x, y, z, floor_grid=floor_grid, origin_xy=origin_xy, origin_shift=origin_shift, cell_size=cell_size
    )
    if not ok_c:
        return False, float(z)
    r = float(HULL_HALF_WIDTH)
    for dx, dy in ((r, r), (r, -r), (-r, r), (-r, -r)):
        ok_k, fz_k = _snap_local_point_to_floor(
            x + dx,
            y + dy,
            floor_z,
            floor_grid=floor_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if not ok_k or abs(fz_k - floor_z) > float(STEP_HEIGHT):
            return False, float(z)
    return True, floor_z


def _collect_stage_floor_points(sim_map: SimMap) -> list[tuple[float, float, float]]:
    """Collect spawn points and objective positions that must have matching storey floors."""
    pts: list[tuple[float, float, float]] = []
    for stage in sim_map.stages:
        if stage.objective is not None:
            pos = stage.objective.position
            pts.append((float(pos[0]), float(pos[1]), float(pos[2])))
        for zone in (stage.attacker_spawn, stage.defender_spawn):
            if zone is None:
                continue
            for sp in zone.spawn_points:
                pts.append((float(sp[0]), float(sp[1]), float(sp[2])))
    return pts


def _box_mesh_triangles(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    z_span: tuple[float, float],
    cell: float,
) -> MeshTriangles:
    """Build ``MeshTriangles`` clipped to ``(box, z_span)`` with precomputed non-wall and sheet indices."""
    keep = ~np.asarray(mesh.no_floor_faces, np.bool_)
    faces_all = np.asarray(mesh.faces, np.int64)
    keep_idx = np.flatnonzero(keep)
    tri_k = np.asarray(mesh.vertices, np.float64)[faces_all[keep_idx]]
    lo_k = tri_k.min(axis=1)
    hi_k = tri_k.max(axis=1)
    in_box = (
        (hi_k[:, 0] >= box[0] - cell)
        & (lo_k[:, 0] <= box[2] + cell)
        & (hi_k[:, 1] >= box[1] - cell)
        & (lo_k[:, 1] <= box[3] + cell)
        & (hi_k[:, 2] >= z_span[0])
        & (lo_k[:, 2] <= z_span[1])
    )
    own_mask = np.zeros(len(faces_all), dtype=np.bool_)
    own_mask[keep_idx[in_box]] = True
    faces = faces_all[own_mask]
    tri = tri_k[in_box]
    lo = lo_k[in_box]
    hi = hi_k[in_box]
    sheets = np.asarray(mesh.sheet_faces, np.bool_)[own_mask]
    width = _side_widths(faces, tri)
    if len(tri):
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        non_wall_ids = np.flatnonzero(~_is_wall(tri, nz))
    else:
        nz = np.zeros(0, np.float64)
        non_wall_ids = np.zeros(0, np.int64)
    sheet_ids = np.flatnonzero(sheets)
    # Keep ``own=keep`` (all non-no_floor_faces mesh faces) rather than the box/z_span subset so
    # ``_with_solids`` still recognizes tall solids whose representative face lies above ``z_span[1]``.
    return MeshTriangles(
        tri,
        lo,
        hi,
        sheets,
        None,
        mesh,
        width=width,
        own=keep,
        nz=nz,
        non_wall_ids=non_wall_ids,
        non_wall_lo=lo[non_wall_ids],
        non_wall_hi=hi[non_wall_ids],
        sheet_ids=sheet_ids,
    )


def _build_tiled_hull_field(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    z_span: tuple[float, float],
    *,
    cell: float = CELL,
    tile_cells: int = _HULL_TILE_CELLS,
) -> HullField:
    """Build a ``HullField`` (without ``SightField``) by rasterizing ``box`` in haloed tiles to cap peak RSS."""
    tris = _box_mesh_triangles(mesh, box, z_span, cell)
    corner, nx, ny = _grid(box, cell)
    floors = np.full((nx, ny, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((nx, ny, LAYERS), dtype=np.float32)
    tile_specs: list[tuple[int, int, int, int, int, int]] = []
    tile_reqs: list[tuple[npt.NDArray[np.float64], tuple[float, float]]] = []
    for ix0 in range(0, nx, tile_cells):
        ix1 = min(nx, ix0 + tile_cells)
        sx0 = max(0, ix0 - 1)
        t_min_x = float(box[0]) if sx0 == 0 else float(corner[0] + 0.5 + sx0 * cell)
        t_max_x = float(box[2]) if ix1 == nx else min(float(corner[0] + ix1 * cell), float(box[2]))
        for iy0 in range(0, ny, tile_cells):
            iy1 = min(ny, iy0 + tile_cells)
            sy0 = max(0, iy0 - 1)
            t_min_y = float(box[1]) if sy0 == 0 else float(corner[1] + 0.5 + sy0 * cell)
            t_max_y = float(box[3]) if iy1 == ny else min(float(corner[1] + iy1 * cell), float(box[3]))
            tile_box = np.asarray([t_min_x, t_min_y, t_max_x, t_max_y], dtype=np.float64)
            tile_specs.append((ix0, ix1, sx0, iy0, iy1, sy0))
            tile_reqs.append((tile_box, z_span))

    for start in range(0, len(tile_reqs), _HULL_TILE_BATCH):
        chunk_reqs = tile_reqs[start : start + _HULL_TILE_BATCH]
        chunk_specs = tile_specs[start : start + _HULL_TILE_BATCH]
        hits_chunk = field_hits_many(tris, chunk_reqs, cell)
        hf_chunk = fields_from_hits(hits_chunk)
        for (ix0, ix1, sx0, iy0, iy1, sy0), hf_tile in zip(chunk_specs, hf_chunk, strict=True):
            ox0 = ix0 - sx0
            oy0 = iy0 - sy0
            tx = min(ix1 - ix0, hf_tile.floors.shape[0] - ox0)
            ty = min(iy1 - iy0, hf_tile.floors.shape[1] - oy0)
            floors[ix0 : ix0 + tx, iy0 : iy0 + ty] = hf_tile.floors[ox0 : ox0 + tx, oy0 : oy0 + ty]
            free[ix0 : ix0 + tx, iy0 : iy0 + ty] = hf_tile.free[ox0 : ox0 + tx, oy0 : oy0 + ty]
        del hits_chunk, hf_chunk
    return HullField(origin=corner.astype(np.float32), floors=floors, free=free, sight=None)


def _load_simmesh_for_hull(
    sim_map: SimMap,
    sim_cache: Path | None,
    raw_mesh: CollisionMesh | None,
) -> CollisionMesh | None:
    """Return ``raw_mesh`` when provided, otherwise load ``<map>.simmesh.npz`` from ``sim_cache``."""
    if raw_mesh is not None:
        return raw_mesh
    if sim_cache is None:
        return None
    simmesh_path = Path(sim_cache) / f"{sim_map.map_name}{_SIMMESH_SUFFIX}"
    if not simmesh_path.is_file():
        return None
    try:
        return read_mesh(simmesh_path)
    except (RegionError, OSError, KeyError, ValueError):
        return None


def _resolve_hull_field(
    sim_map: SimMap,
    hull_field: HullField | None,
    sim_cache: Path | None,
    *,
    raw_mesh: CollisionMesh | None = None,
) -> HullField | None:
    """Resolve ``HullField`` from explicit argument, ``sim_map.hull_field``, or ``.simmesh.npz``."""
    if hull_field is not None:
        return hull_field
    if sim_map.hull_field is not None:
        return sim_map.hull_field
    loaded_mesh = _load_simmesh_for_hull(sim_map, sim_cache, raw_mesh) if sim_map.areas else None
    if loaded_mesh is None:
        return None
    mesh = without_doors(sim_map, loaded_mesh, breakables=True)
    # Attach nav area polygons so multi-storey cells retain walkable ground floors over upper roofs.
    mesh.walked = walked_areas(sim_map)
    del loaded_mesh
    xs = [float(c[0]) for a in sim_map.areas for c in a.corners]
    ys = [float(c[1]) for a in sim_map.areas for c in a.corners]
    zs = [float(c[2]) for a in sim_map.areas for c in a.corners]
    box = np.asarray([min(xs) - 64.0, min(ys) - 64.0, max(xs) + 64.0, max(ys) + 64.0], dtype=np.float64)
    span = (float(min(zs) - 128.0), float(max(zs) + 512.0))
    field = _build_tiled_hull_field(mesh, box, span)
    # Shift origin by -0.5 * CELL so cell (i, j) centers align with HullField grid points (origin + i * CELL).
    field = replace(field, origin=(field.origin - np.float32(0.5 * CELL)).astype(np.float32))
    del mesh
    gc.collect()
    trim_heap()
    return field


def _build_world_spatial_grids(
    sim_map: SimMap,
    *,
    hull_field: HullField | None,
    sight_field: SightField | None,
    sim_cache: Path | None,
    resolved_blocked: frozenset[tuple[int, int]],
    cell_size: float,
    raw_mesh: CollisionMesh | None = None,
    device: jax.Device | None = None,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.float32],
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    SightField | None,
    bool,
]:
    """Build hull floor/free grids, baked SDFs, and wall/cover masks for ``map_spec_from_world``."""
    resolved_hull = _resolve_hull_field(sim_map, hull_field, sim_cache, raw_mesh=raw_mesh)
    hull_from_simmesh = hull_field is None and sim_map.hull_field is None and resolved_hull is not None
    resolved_sight = (
        sight_field if sight_field is not None else (None if resolved_hull is None else resolved_hull.sight)
    )
    free_grid: npt.NDArray[np.float32] | None = None
    if resolved_hull is not None:
        walk_stand, walk_crouch, floor_grid, free_grid, raw_origin = _extract_hull_grids_with_free(
            resolved_hull, cell_size=cell_size
        )
        if hull_from_simmesh:
            del resolved_hull
    else:
        walk_stand, walk_crouch, floor_grid, raw_origin = _rasterize_areas_grid(
            sim_map.areas,
            cell_size,
            edges=sim_map.edges,
            blocked_links=resolved_blocked,
            extra_points=_collect_stage_floor_points(sim_map),
        )
    sdf_stand_np, sdf_crouch_np = bake_clearance_sdfs((walk_stand, walk_crouch), cell_size=cell_size)
    wall_flags_np = (~walk_stand).astype(np.bool_)
    cover_flags_np = _build_cover_flags(walk_stand, resolved_sight).astype(np.bool_, copy=False)
    if device is not None:
        sdf_stand_j = jax.device_put(sdf_stand_np, device)
        sdf_crouch_j = jax.device_put(sdf_crouch_np, device)
        wall_flags_j = jax.device_put(wall_flags_np, device)
        cover_flags_j = jax.device_put(cover_flags_np, device)
    else:
        sdf_stand_j = jnp.asarray(sdf_stand_np, dtype=jnp.float32)
        sdf_crouch_j = jnp.asarray(sdf_crouch_np, dtype=jnp.float32)
        wall_flags_j = jnp.asarray(wall_flags_np, dtype=jnp.bool_)
        cover_flags_j = jnp.asarray(cover_flags_np, dtype=jnp.bool_)
    return (
        floor_grid,
        free_grid,
        raw_origin,
        sdf_stand_j,
        sdf_crouch_j,
        wall_flags_j,
        cover_flags_j,
        resolved_sight,
        hull_from_simmesh,
    )
