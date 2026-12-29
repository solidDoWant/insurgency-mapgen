"""Offline bridge from real ``SimMap`` / ``HullField`` / ``SightField`` worlds to ``core`` tables.

Converts parsed BSP/nav simulator maps and optional collision, sight, and weapon stat tables
into power-of-two bucketed :class:`~mapgen.sim.core.state.SimStaticTables`, :class:`SimConfig`,
and :class:`ObjectiveRules` bundled in :class:`MapSpec`.

All distance-transform SDF baking and shortest-path precomputation run in pure NumPy/SciPy at
build time, storing strictly ``float32`` / ``int32`` / ``int16`` / ``int8`` / ``bool`` arrays
for runtime execution on :mod:`mapgen.sim.core.step`.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import gc
import json
import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any, Final, NamedTuple, TypeGuard, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, shortest_path

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import weapon_slots
from mapgen.sim._hullfield_build import MeshTriangles, _grid, _side_widths
from mapgen.sim.core.ballistics import (
    DEFAULT_FRIENDLY_FIRE_SCALE,
    DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE,
    BallisticsTables,
    default_ballistics_tables,
)
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.movement import DEFAULT_LOADOUT_WEIGHT
from mapgen.sim.core.objectives import DEFAULT_ZONE_RADIUS, ObjectiveRules
from mapgen.sim.core.sight import bake_clearance_sdf
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    DEFAULT_AGENTS,
    DEFAULT_RAYS,
    MAX_FLOOR_LAYERS,
    NO_INDEX,
    SPAWN_FLOOR_MAX_ABOVE_Z,
    SPAWN_FLOOR_MAX_BELOW_Z,
    SPAWN_SLOT_MIN_SPACING,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    bucket_caps_for,
    pad_to_cap,
)
from mapgen.sim.core.step import WEAPON_OBS_COLUMNS
from mapgen.sim.doors import player_can_open
from mapgen.sim.hullfield import (
    CELL,
    HULL_HALF_WIDTH,
    LAYERS,
    STANCE_HEIGHTS,
    STEP_HEIGHT,
    HullField,
    field_hits,
    fields_from_hits,
)
from mapgen.sim.hullroutes import walked_areas, without_doors
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap
from mapgen.sim.regions import RegionError, read_mesh
from mapgen.sim.sightfield import RISE as SIGHT_RISE
from mapgen.sim.sightfield import SightField
from mapgen.workerpool import trim_heap

# Sidecar JSON files emitted alongside <map>.simmap.json containing unwalkable directed nav links.
_HULL_LINKS_SUFFIX: Final = ".simhull.json"
_BORDER_LEDGES_SUFFIX: Final = ".borderledges.json"
_SIMMESH_SUFFIX: Final = ".simmesh.npz"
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

# Fallback grid border padding (cells) when rasterizing nav areas without a HullField.
_FALLBACK_BORDER_CELLS: Final = 4
# Vertical merge threshold (world units) for collapsing same-storey floor surfaces.
FLOOR_LAYER_MERGE_Z: Final[float] = 28.0
# Vertical match tolerance (world units) when verifying spawn/objective floor coverage.
_STOREY_MATCH_TOL_Z: Final[float] = 40.0
# Default cap on area count for full next-hop matrix reconstruction.
DEFAULT_MAX_ALL_PAIRS_AREAS: Final = 256
# Vertical error multiplier for Z-weighted 3D nav-area lookup so floors above/below are penalized.
_Z_DISTANCE_WEIGHT: Final = 2.0
# Standing and crouching clearance heights (world units) from hullfield.
_STAND_CLEARANCE: Final = float(STANCE_HEIGHTS[0])
_CROUCH_CLEARANCE: Final = float(STANCE_HEIGHTS[1])
# Tile side (cells) when streaming a collision mesh into a HullField to bound peak RSS.
_HULL_TILE_CELLS: Final = 256
# Approximate eye height range in SightField z-boxes for low-cover detection.
_LOW_COVER_MAX_Z: Final = 52.0
_LOW_COVER_EYE_Z: Final = 64.0
# Default fallback weapon scalars matching ballistics defaults.
_DEFAULT_TACTICAL_RELOAD: Final = 2.2
_DEFAULT_DRY_RELOAD: Final = 2.8
_DEFAULT_DRAW_TIME: Final = 0.55
_DEFAULT_SIGHTS_TIME: Final = 0.25
_DEFAULT_FALLOFF_START: Final = 500.0
_DEFAULT_FALLOFF_END: Final = 2500.0
_DEFAULT_SPREAD_HIP: Final = 0.035
_DEFAULT_SPREAD_ADS: Final = 0.004
_DEFAULT_SPREAD_PER_SHOT: Final = 0.0
_DEFAULT_SPREAD_RECOVER: Final = 0.08
_DEFAULT_SUPPRESSION: Final = 35.0
_DEFAULT_RECOIL_PITCH: Final = 1.2
_DEFAULT_RECOIL_YAW: Final = 0.5
_DEFAULT_RECOIL_RECOVER: Final = 6.0
# Multiplier converting base ADS cone spread (tan half-angle) to hip spread when only one cone is given.
_HIP_SPREAD_SCALE: Final = 1.0
# Fallback cocking durations (seconds) when a bolt-action or pump-action firearm lacks
# both ``rounds_per_minute`` and a ``weapon_timings.json`` cocking entry.
_DEFAULT_BOLT_COCKING_TIME: Final = 1.55
_DEFAULT_PUMP_COCKING_TIME: Final = 0.75

DEFAULT_WEAPON_STATS_PATH: Final = Path(__file__).resolve().parents[1] / "weapon_stats.json"
DEFAULT_WEAPON_TIMINGS_PATH: Final = Path(__file__).resolve().parents[1] / "weapon_timings.json"
USE_DEFAULT_WEAPON_STATS: Final = object()


@cache
def _load_default_weapon_stats_cached(path_str: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path_str).read_text(encoding="utf-8")))


def default_game_weapon_stats_doc(path: Path = DEFAULT_WEAPON_STATS_PATH) -> dict[str, Any]:
    """Load the committed game ``weapon_stats.json`` mapping without legacy simulator imports."""
    return _load_default_weapon_stats_cached(str(path))


@cache
def _load_default_weapon_timings_cached(path_str: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path_str).read_text(encoding="utf-8")))


def default_game_weapon_timings_doc(path: Path = DEFAULT_WEAPON_TIMINGS_PATH) -> dict[str, Any]:
    """Load the committed game ``weapon_timings.json`` mapping without legacy simulator imports."""
    return _load_default_weapon_timings_cached(str(path))


def resolve_weapon_stats_doc(weapon_stats_doc: Mapping[str, Any] | object | None) -> Mapping[str, Any] | None:
    """Resolve an optional ``weapon_stats_doc`` argument, loading the built-in table by default."""
    if weapon_stats_doc is USE_DEFAULT_WEAPON_STATS:
        if DEFAULT_WEAPON_STATS_PATH.is_file():
            return default_game_weapon_stats_doc()
        return None
    return cast(Mapping[str, Any] | None, weapon_stats_doc)


class MapSpec(NamedTuple):
    """Bucketed GPU-ready static map specification derived from a real simulator world."""

    map_name: str
    tables: SimStaticTables
    config: SimConfig
    rules: ObjectiveRules
    origin_xy: jax.Array  # float32[2] original world XY offset corresponding to local (0, 0)
    cell_size: float
    wall_flags: jax.Array  # bool[W, H] True on solid/non-walkable cells
    cover_flags: jax.Array  # bool[W, H] True on low-cover or wall-adjacent cells
    valid_area_count: int
    valid_edge_count: int
    valid_door_count: int
    valid_breakable_count: int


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


def _compute_walk_matrices_jax(
    num_areas: int,
    edge_src: npt.NDArray[np.int32],
    edge_dst: npt.NDArray[np.int32],
    edge_dist: npt.NDArray[np.float32],
    area_cap: int,
    *,
    max_all_pairs_areas: int,
    target_indices: Sequence[int] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Build padded ``(walk_next[cap, cap], walk_dist[cap, cap])`` directly as JAX arrays.

    For small maps (``num_areas <= max_all_pairs_areas``), delegates to :func:`_compute_walk_matrices`.
    For large maps, scatters only the sparse diagonal, direct edges, and target columns directly into
    JAX buffers so two dense ``area_cap x area_cap`` NumPy copies are never held alongside JAX buffers.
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
        return jnp.asarray(walk_next_np, dtype=jnp.int32), jnp.asarray(walk_dist_np, dtype=jnp.float32)

    idx = np.arange(num_areas, dtype=np.int32)
    empty_i = np.zeros((0,), dtype=np.int32)
    empty_f = np.zeros((0,), dtype=np.float32)
    if edge_src.size == 0:
        return (
            _JIT_SCATTER_WALK_NEXT(area_cap, (empty_i, empty_i), (empty_i, empty_i, empty_i), idx),
            _JIT_SCATTER_WALK_DIST(area_cap, (empty_i, empty_i, empty_f), (empty_i, empty_i, empty_f), idx),
        )

    weights = np.maximum(edge_dist, np.float32(1e-3))
    best_edges: dict[tuple[int, int], float] = {}
    for src, dst, w in zip(edge_src.tolist(), edge_dst.tolist(), weights.tolist(), strict=True):
        if 0 <= src < num_areas and 0 <= dst < num_areas and src != dst:
            key = (src, dst)
            prev = best_edges.get(key)
            if prev is None or w < prev:
                best_edges[key] = w

    if not best_edges:
        return (
            _JIT_SCATTER_WALK_NEXT(area_cap, (empty_i, empty_i), (empty_i, empty_i, empty_i), idx),
            _JIT_SCATTER_WALK_DIST(area_cap, (empty_i, empty_i, empty_f), (empty_i, empty_i, empty_f), idx),
        )

    u_arr = np.fromiter((k[0] for k in best_edges), dtype=np.int32, count=len(best_edges))
    v_arr = np.fromiter((k[1] for k in best_edges), dtype=np.int32, count=len(best_edges))
    w_arr64 = np.fromiter(best_edges.values(), dtype=np.float64, count=len(best_edges))
    w_arr32 = w_arr64.astype(np.float32)

    sp_rows = empty_i
    sp_cols = empty_i
    sp_next = empty_i
    sp_dist = empty_f
    if target_indices:
        dedup_targets = sorted({int(t) for t in target_indices if 0 <= int(t) < num_areas})
        if dedup_targets:
            graph = csr_matrix((w_arr64, (u_arr, v_arr)), shape=(num_areas, num_areas))
            rev_graph = graph.T.tocsr()
            tgt_arr = np.asarray(dedup_targets, dtype=np.int32)
            dist_rev, pred_rev = shortest_path(
                rev_graph,
                directed=True,
                indices=tgt_arr,
                return_predecessors=True,
            )
            dist_cols = np.where(np.isfinite(dist_rev), dist_rev, np.inf).T.astype(np.float32)
            pred_cols = pred_rev.T
            valid = pred_cols >= 0
            r_idx, c_idx = np.nonzero(valid)
            sp_rows = r_idx.astype(np.int32)
            sp_cols = tgt_arr[c_idx].astype(np.int32)
            sp_next = pred_cols[r_idx, c_idx].astype(np.int32)
            sp_dist = dist_cols[r_idx, c_idx].astype(np.float32)

    walk_next_j = _JIT_SCATTER_WALK_NEXT(area_cap, (u_arr, v_arr), (sp_rows, sp_cols, sp_next), idx)
    walk_dist_j = _JIT_SCATTER_WALK_DIST(area_cap, (u_arr, v_arr, w_arr32), (sp_rows, sp_cols, sp_dist), idx)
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
        edge_dist_raw,
        valid_edges,
    )


def _build_sight_table(
    sim_map: SimMap,
    num_areas: int,
    area_cap: int,
) -> npt.NDArray[np.bool_]:
    """Unpack packed visibility matrix (preferring BSP ray visibility) and pad to ``[cap, cap]``."""
    out = np.zeros((area_cap, area_cap), dtype=np.bool_)
    if num_areas <= 0:
        return out
    packed = sim_map.ray_visibility if sim_map.ray_visibility is not None else sim_map.visibility
    arr = np.asarray(packed)
    if arr.ndim == 2 and arr.shape[0] >= num_areas and arr.shape[1] > 0:
        bits = np.unpackbits(arr[:num_areas].astype(np.uint8), axis=1)[:, :num_areas]
        out[:num_areas, :num_areas] = bits.astype(np.bool_)
    else:
        out[:num_areas, :num_areas] = True
    idx = np.arange(num_areas, dtype=np.int32)
    out[idx, idx] = True
    return out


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


# Maximum XY search radius (world units) when snapping non-standable area centers or spawn slots.
_STANDABLE_SNAP_MAX_RADIUS: Final[float] = 64.0
# Same-storey Z band (world units) when snapping non-standable area centers or spawn slots.
_STANDABLE_SNAP_MAX_BELOW_Z: Final[float] = 48.0
_STANDABLE_SNAP_MAX_ABOVE_Z: Final[float] = float(STEP_HEIGHT)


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
    for i in range(int(out.shape[0])):
        px, py, pz = float(out[i, 0]), float(out[i, 1]), float(out[i, 2])
        ok0, _ = _hullfield_footprint_fits_np(
            px,
            py,
            pz,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if ok0:
            continue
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


def _safe_float(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _extract_range_mean(value: Any, default: float) -> float:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        nums = [_safe_float(item, float("nan")) for item in value]
        finite = [n for n in nums if math.isfinite(n)]
        if finite:
            return sum(finite) / len(finite)
        return default
    return _safe_float(value, default)


def _extract_range_max_abs(value: Any, default: float) -> float:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        nums = [abs(_safe_float(item, float("nan"))) for item in value]
        finite = [n for n in nums if math.isfinite(n)]
        if finite:
            return max(finite)
        return default
    return abs(_safe_float(value, default))


def _extract_spread_deg(value: Any) -> float | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        nums = [abs(_safe_float(item, float("nan"))) for item in value[:2]]
        finite = [n for n in nums if math.isfinite(n)]
        return max(finite) if finite else None
    out = _safe_float(value, float("nan"))
    return abs(out) if math.isfinite(out) else None


def _sorted_distance_values(mapping: Mapping[str, Any], prefix: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for key, raw_val in mapping.items():
        if not key.startswith(prefix):
            continue
        dist = _safe_float(key[len(prefix) :], float("nan"))
        val = _safe_float(raw_val, float("nan"))
        if math.isfinite(dist) and math.isfinite(val):
            pairs.append((dist, val))
    pairs.sort(key=lambda item: item[0])
    return pairs


def _interp_curve(mapping: Mapping[str, Any], prefix: str, x: float, default: float) -> float:
    """Evaluate a theater curve ``<prefix><weight>`` at ``x`` with endpoint clamping."""
    pairs = _sorted_distance_values(mapping, prefix)
    if not pairs:
        return default
    return float(np.interp(x, [p[0] for p in pairs], [p[1] for p in pairs]))


def _cocking_seconds_for(
    weapon_name: str | None,
    w_entry: Mapping[str, Any],
    cocking_map: Mapping[str, Any] | None,
) -> float | None:
    """Return the cocking cycle duration (seconds) for a bolt-action or pump-action firearm."""
    if weapon_name is not None and isinstance(cocking_map, Mapping):
        entry = cocking_map.get(weapon_name)
        if isinstance(entry, Mapping):
            base = _safe_float(entry.get(""), 0.0)
            if base > 0.0:
                return base
    raw_modes = w_entry.get("fire_modes")
    if isinstance(raw_modes, Sequence) and not isinstance(raw_modes, (str, bytes)):
        mode_set = {str(m).lower() for m in raw_modes}
        if "bolt" in mode_set:
            return _DEFAULT_BOLT_COCKING_TIME
        if "pump" in mode_set:
            return _DEFAULT_PUMP_COCKING_TIME
    return None


def _resolve_fire_interval(
    weapon_name: str | None,
    w_entry: Mapping[str, Any],
    vals: Mapping[str, Any],
    cocking_map: Mapping[str, Any] | None,
) -> float | None:
    """Resolve shot-to-shot interval (seconds) from RPM, or ``fire_cycle`` plus cocking time."""
    rpm = _safe_float(vals.get("rounds_per_minute"), 0.0)
    if rpm > 0.0:
        return max(1.0 / 64.0, 60.0 / rpm)
    w_type = w_entry.get("type")
    if w_type is not None and w_type != "ballistic":
        return None
    fire_cycle = _safe_float(vals.get("fire_cycle"), 0.0)
    cocking = _cocking_seconds_for(weapon_name, w_entry, cocking_map)
    if fire_cycle > 0.0 and cocking is not None:
        return max(1.0 / 64.0, fire_cycle + cocking)
    if cocking is not None:
        return max(1.0 / 64.0, cocking)
    if fire_cycle > 0.0:
        return max(1.0 / 64.0, fire_cycle)
    return None


def extract_weapon_row(
    w_entry: Mapping[str, Any],
    ammo_map: Mapping[str, Any],
    *,
    weapon_name: str | None = None,
    cocking_map: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse one firearm entry from a ``weapon_stats`` document, or return ``None`` if unusable.

    Supports both automatic/semi-automatic firearms defined via ``rounds_per_minute`` and
    bolt-action rifles / pump shotguns defined via ``fire_cycle`` (combined with the matching
    cocking duration from ``cocking_map`` when available, or a class-appropriate fallback).
    """
    vals = w_entry.get("values")
    ammo_name = w_entry.get("ammo")
    if not isinstance(vals, Mapping) or not isinstance(ammo_name, str):
        return None
    ammo = ammo_map.get(ammo_name)
    if not isinstance(ammo, Mapping):
        return None
    interval = _resolve_fire_interval(weapon_name, w_entry, vals, cocking_map)
    if interval is None:
        return None
    raw_clip = _safe_float(vals.get("ammo_clip/clip_max_rounds"), _safe_float(ammo.get("magsize"), 30.0))
    dmg_pairs = [(d, v) for d, v in _sorted_distance_values(ammo, "damage/") if v >= 0.0]
    if dmg_pairs:
        falloff_start = max(0.0, dmg_pairs[0][0])
        dmg_near = max(1.0, dmg_pairs[0][1])
        falloff_end = max(falloff_start + 1.0, dmg_pairs[-1][0])
        dmg_far = max(1.0, min(dmg_near, dmg_pairs[-1][1]))
    else:
        falloff_start = _DEFAULT_FALLOFF_START
        dmg_near = 45.0
        falloff_end = _DEFAULT_FALLOFF_END
        dmg_far = 20.0
    pen_pairs = [(d, v) for d, v in _sorted_distance_values(ammo, "penetrationpower/") if v >= 0.0]
    pen = pen_pairs[0][1] if pen_pairs else 100.0
    spread_deg = _extract_spread_deg(vals.get("ballistics/spread"))
    if spread_deg is not None:
        spread_ads = max(0.0, math.tan(math.radians(min(spread_deg, 89.0))))
        spread_hip = max(spread_ads, spread_ads * _HIP_SPREAD_SCALE)
    else:
        spread_hip = _DEFAULT_SPREAD_HIP
        spread_ads = _DEFAULT_SPREAD_ADS
    recoil_pitch = max(0.0, _extract_range_mean(vals.get("recoil/recoil_vertical_range"), _DEFAULT_RECOIL_PITCH))
    recoil_yaw = max(0.0, _extract_range_max_abs(vals.get("recoil/recoil_lateral_range"), _DEFAULT_RECOIL_YAW))
    recoil_recover = max(0.1, _safe_float(vals.get("recoil/recoil_rest_rate"), _DEFAULT_RECOIL_RECOVER))
    recoil_aim_punch = max(0.0, min(1.0, _extract_range_mean(vals.get("recoil/recoil_aim_punch"), 0.0)))
    recoil_base = max(0.0, _interp_curve(vals, "recoil/recoilbasefracbyweight/", DEFAULT_LOADOUT_WEIGHT, 1.0))
    recoil_move = max(0.0, _interp_curve(vals, "recoil/recoilmovefracbyweight/", DEFAULT_LOADOUT_WEIGHT, 1.0))
    recoil_stand = max(0.0, _interp_curve(vals, "recoil/recoilstandfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 1.0))
    recoil_crouch = max(0.0, _interp_curve(vals, "recoil/recoilcrouchfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 0.75))
    recoil_prone = max(0.0, _interp_curve(vals, "recoil/recoilpronefracbyweight/", DEFAULT_LOADOUT_WEIGHT, 0.40))
    recoil_max = max(0.0, _interp_curve(vals, "recoil/recoilmaxfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 2.0))
    recoil_bipod = max(0.0, _interp_curve(vals, "recoil/recoilbipodfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 0.35))
    reload_speed = _safe_float(vals.get("reload_speed"), 1.0)
    if reload_speed <= 0.0:
        reload_speed = 1.0
    return {
        "clip": min(int(max(1, round(raw_clip))), 32767),
        "interval": interval,
        "reload_tactical": max(0.1, _DEFAULT_TACTICAL_RELOAD / reload_speed),
        "reload_dry": max(0.1, _DEFAULT_DRY_RELOAD / reload_speed),
        "base_dmg": dmg_near,
        "min_dmg": dmg_far,
        "falloff_start": falloff_start,
        "falloff_end": falloff_end,
        "hitgroup": (
            _safe_float(ammo.get("damagehitgroups/hitgroup_chest"), 1.0),
            _safe_float(ammo.get("damagehitgroups/hitgroup_head"), 4.0),
            _safe_float(ammo.get("damagehitgroups/hitgroup_leftarm"), 0.7),
        ),
        "pen": pen,
        "recoil_pitch": recoil_pitch,
        "recoil_yaw": recoil_yaw,
        "recoil_recover": recoil_recover,
        "recoil_aim_punch": recoil_aim_punch,
        "recoil_base": recoil_base,
        "recoil_move": recoil_move,
        "recoil_stand": recoil_stand,
        "recoil_crouch": recoil_crouch,
        "recoil_prone": recoil_prone,
        "recoil_max": recoil_max,
        "recoil_bipod": recoil_bipod,
        "spread_hip": spread_hip,
        "spread_ads": spread_ads,
        "supp": max(0.0, _safe_float(ammo.get("suppressionincrement"), _DEFAULT_SUPPRESSION)),
        "closed_bolt": _safe_float(vals.get("closed_bolt"), 1.0) != 0.0,
        "single_round": _safe_float(vals.get("ballistics/singlereload"), 0.0) > 0.0,
        "is_shotgun": (w_entry.get("class") == "shotgun") or (_safe_float(ammo.get("bulletcount"), 1.0) > 1.0),
        "can_reload_crawl": _weapon_flag_enabled(vals, w_entry, "can_reload_crawl"),
        "can_reload_sprint": _weapon_flag_enabled(vals, w_entry, "can_reload_sprint", default=True),
        "can_reload_jump": _weapon_flag_enabled(vals, w_entry, "can_reload_jump"),
    }


def _weapon_flag_enabled(
    vals: Mapping[str, Any],
    entry: Mapping[str, Any],
    key: str,
    *,
    default: bool = False,
) -> bool:
    """Read an optional boolean/numeric per-weapon capability flag."""
    raw = vals.get(key)
    if raw is None:
        raw = entry.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return _safe_float(raw, 1.0 if default else 0.0) > 0.0


_extract_weapon_row = extract_weapon_row


def _build_ballistics_from_weapon_stats(
    weapon_stats_doc: Mapping[str, Any] | None,
    *,
    weapon_timings_doc: Mapping[str, Any] | None = None,
) -> BallisticsTables:
    """Convert a ``weapon_stats`` JSON mapping into float32/int ``BallisticsTables``."""
    if not weapon_stats_doc:
        return default_ballistics_tables()
    weapons = weapon_stats_doc.get("weapons")
    ammo_map = weapon_stats_doc.get("ammo")
    if not isinstance(weapons, Mapping) or not isinstance(ammo_map, Mapping):
        return default_ballistics_tables()

    resolved_timings = weapon_timings_doc
    if resolved_timings is None and DEFAULT_WEAPON_TIMINGS_PATH.is_file():
        resolved_timings = default_game_weapon_timings_doc()
    raw_cocking = resolved_timings.get("cocking") if isinstance(resolved_timings, Mapping) else None
    cocking_map = raw_cocking if isinstance(raw_cocking, Mapping) else None

    weapon_slot_map = weapon_slots.load().get("weapons", {})
    named_rows = [
        (name, row)
        for name in sorted(weapons)
        if isinstance((entry := weapons[name]), Mapping)
        and (row := extract_weapon_row(entry, ammo_map, weapon_name=name, cocking_map=cocking_map)) is not None
    ]
    if not named_rows:
        return default_ballistics_tables()

    rows = [row for _, row in named_rows]
    sec_indices = [
        i
        for i, (name, _) in enumerate(named_rows)
        if isinstance(weapon_slot_map, Mapping)
        and isinstance(slot_entry := weapon_slot_map.get(name), Mapping)
        and slot_entry.get("slot") == "secondary"
    ]
    secondary_weapon_ids = jnp.asarray(sec_indices, dtype=jnp.int32) if sec_indices else None

    n = len(rows)
    return BallisticsTables(
        clip_size=jnp.asarray([r["clip"] for r in rows], dtype=jnp.int16),
        fire_interval=jnp.asarray([r["interval"] for r in rows], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([r["reload_tactical"] for r in rows], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([r["reload_dry"] for r in rows], dtype=jnp.float32),
        draw_time=jnp.full((n,), _DEFAULT_DRAW_TIME, dtype=jnp.float32),
        sights_time=jnp.full((n,), _DEFAULT_SIGHTS_TIME, dtype=jnp.float32),
        base_damage=jnp.asarray([r["base_dmg"] for r in rows], dtype=jnp.float32),
        min_damage=jnp.asarray([r["min_dmg"] for r in rows], dtype=jnp.float32),
        falloff_start=jnp.asarray([r["falloff_start"] for r in rows], dtype=jnp.float32),
        falloff_end=jnp.asarray([r["falloff_end"] for r in rows], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([r["hitgroup"] for r in rows], dtype=jnp.float32),
        penetration_power=jnp.asarray([r["pen"] for r in rows], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([r["recoil_pitch"] for r in rows], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([r["recoil_yaw"] for r in rows], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([r["recoil_recover"] for r in rows], dtype=jnp.float32),
        spread_hip=jnp.asarray([r["spread_hip"] for r in rows], dtype=jnp.float32),
        spread_ads=jnp.asarray([r["spread_ads"] for r in rows], dtype=jnp.float32),
        spread_per_shot=jnp.full((n,), _DEFAULT_SPREAD_PER_SHOT, dtype=jnp.float32),
        spread_recover_rate=jnp.full((n,), _DEFAULT_SPREAD_RECOVER, dtype=jnp.float32),
        suppression_increment=jnp.asarray([r["supp"] for r in rows], dtype=jnp.float32),
        armour_loss=jnp.asarray(0.0, dtype=jnp.float32),
        armour_hitgroup_mult=jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32),
        armour_pen_damage_scale=jnp.asarray(1.0, dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(DEFAULT_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        closed_bolt=jnp.asarray([r["closed_bolt"] for r in rows], dtype=jnp.bool_),
        single_round=jnp.asarray([r["single_round"] for r in rows], dtype=jnp.bool_),
        friendly_fire_spawn_scale=jnp.asarray(DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        is_shotgun=jnp.asarray([r["is_shotgun"] for r in rows], dtype=jnp.bool_),
        can_reload_crawl=jnp.asarray([r["can_reload_crawl"] for r in rows], dtype=jnp.bool_),
        can_reload_sprint=jnp.asarray([r["can_reload_sprint"] for r in rows], dtype=jnp.bool_),
        can_reload_jump=jnp.asarray([r["can_reload_jump"] for r in rows], dtype=jnp.bool_),
        recoil_aim_punch=jnp.asarray([r["recoil_aim_punch"] for r in rows], dtype=jnp.float32),
        recoil_base_scale=jnp.asarray([r["recoil_base"] for r in rows], dtype=jnp.float32),
        recoil_move_scale=jnp.asarray([r["recoil_move"] for r in rows], dtype=jnp.float32),
        recoil_stand_scale=jnp.asarray([r["recoil_stand"] for r in rows], dtype=jnp.float32),
        recoil_crouch_scale=jnp.asarray([r["recoil_crouch"] for r in rows], dtype=jnp.float32),
        recoil_prone_scale=jnp.asarray([r["recoil_prone"] for r in rows], dtype=jnp.float32),
        recoil_max_scale=jnp.asarray([r["recoil_max"] for r in rows], dtype=jnp.float32),
        recoil_bipod_scale=jnp.asarray([r["recoil_bipod"] for r in rows], dtype=jnp.float32),
        secondary_weapon_ids=secondary_weapon_ids,
    )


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


def _build_sight_bvh_from_collision_mesh(
    mesh: CollisionMesh,
    origin_shift: npt.NDArray[np.float32],
    *,
    exclude_doors: bool = False,
    exclude_breakables: bool = False,
) -> SightBVH | None:
    """Build a recentered ``float32``/``int32`` :class:`SightBVH` from sight-blocking faces."""
    keep = (~mesh.clip_faces) & (~mesh.see_through_faces) & (~mesh.pane_faces)
    if mesh.face_sources is not None:
        if exclude_doors:
            keep = keep & (~np.isin(mesh.face_sources, ("func_door", "func_door_rotating")))
        if exclude_breakables:
            keep = keep & (mesh.face_sources != "func_breakable")
    faces = mesh.faces[keep]
    if len(faces) == 0:
        return None
    verts = mesh.vertices.astype(np.float64, copy=True)
    verts[:, 0] -= float(origin_shift[0])
    verts[:, 1] -= float(origin_shift[1])
    return build_sight_bvh(verts, faces)


def _build_sight_bvh_from_simmesh_npz(
    path: Path,
    origin_shift: npt.NDArray[np.float32],
) -> SightBVH | None:
    """Build a recentered ``float32``/``int32`` :class:`SightBVH` from a ``<map>.simmesh.npz`` sidecar."""
    with np.load(path, allow_pickle=False) as archive:
        verts = np.asarray(archive["vertices"], dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(archive["faces"], dtype=np.int64).reshape(-1, 3)
        if len(faces) == 0:
            return None
        keep = np.ones(len(faces), dtype=np.bool_)
        for key in ("clip_faces", "glass_faces", "grate_faces", "pane_faces"):
            if key in archive.files:
                keep &= ~np.asarray(archive[key], dtype=np.bool_).reshape(-1)
    sight_faces = faces[keep]
    if len(sight_faces) == 0:
        return None
    verts_shifted = verts.copy()
    verts_shifted[:, 0] -= float(origin_shift[0])
    verts_shifted[:, 1] -= float(origin_shift[1])
    return build_sight_bvh(verts_shifted, sight_faces)


def _resolve_sight_bvh(
    sim_map: SimMap,
    *,
    collision_mesh: CollisionMesh | None,
    sim_cache: Path | None,
    origin_shift: npt.NDArray[np.float32],
    exclude_doors: bool,
    exclude_breakables: bool,
) -> SightBVH | None:
    """Resolve static 3D sight BVH from explicit mesh, ``.simmesh.npz`` sidecar, or BSP fallback."""
    if collision_mesh is not None:
        return _build_sight_bvh_from_collision_mesh(
            collision_mesh,
            origin_shift,
            exclude_doors=exclude_doors,
            exclude_breakables=exclude_breakables,
        )
    if sim_cache is not None and sim_map.map_name and Path(sim_map.map_name).name == sim_map.map_name:
        simmesh_path = Path(sim_cache) / f"{sim_map.map_name}{_SIMMESH_SUFFIX}"
        if simmesh_path.is_file():
            return _build_sight_bvh_from_simmesh_npz(simmesh_path, origin_shift)
    if sim_map.bsp_path is not None and sim_map.bsp_path.is_file():
        return _build_sight_bvh_from_collision_mesh(
            sim_map.collision_mesh(),
            origin_shift,
            exclude_doors=exclude_doors,
            exclude_breakables=exclude_breakables,
        )
    return None


def _build_tiled_hull_field(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    z_span: tuple[float, float],
    *,
    cell: float = CELL,
    tile_cells: int = _HULL_TILE_CELLS,
) -> HullField:
    """Build a ``HullField`` (without ``SightField``) by rasterizing ``box`` in haloed tiles to cap peak RSS."""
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
    # Keep ``own=keep`` (all non-no_floor_faces mesh faces) rather than the box/z_span subset so
    # ``_with_solids`` still recognizes tall solids whose representative face lies above ``z_span[1]``.
    tris = MeshTriangles(tri, lo, hi, sheets, None, mesh, width=width, own=keep)

    corner, nx, ny = _grid(box, cell)
    floors = np.full((nx, ny, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((nx, ny, LAYERS), dtype=np.float32)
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
            hits = field_hits(tris, tile_box, z_span, cell)
            hf_tile = fields_from_hits([hits])[0]
            ox0 = ix0 - sx0
            oy0 = iy0 - sy0
            tx = min(ix1 - ix0, hf_tile.floors.shape[0] - ox0)
            ty = min(iy1 - iy0, hf_tile.floors.shape[1] - oy0)
            floors[ix0 : ix0 + tx, iy0 : iy0 + ty] = hf_tile.floors[ox0 : ox0 + tx, oy0 : oy0 + ty]
            free[ix0 : ix0 + tx, iy0 : iy0 + ty] = hf_tile.free[ox0 : ox0 + tx, oy0 : oy0 + ty]
            del hits, hf_tile
    return HullField(origin=corner.astype(np.float32), floors=floors, free=free, sight=None)


def _resolve_hull_field(
    sim_map: SimMap,
    hull_field: HullField | None,
    sim_cache: Path | None,
) -> HullField | None:
    """Resolve ``HullField`` from explicit argument, ``sim_map.hull_field``, or ``.simmesh.npz``."""
    if hull_field is not None:
        return hull_field
    if sim_map.hull_field is not None:
        return sim_map.hull_field
    if sim_cache is None or not sim_map.areas:
        return None
    simmesh_path = Path(sim_cache) / f"{sim_map.map_name}{_SIMMESH_SUFFIX}"
    if not simmesh_path.is_file():
        return None
    try:
        raw_mesh = read_mesh(simmesh_path)
    except (RegionError, OSError, KeyError, ValueError):
        return None
    mesh = without_doors(sim_map, raw_mesh, breakables=True)
    # Attach nav area polygons so multi-storey cells retain walkable ground floors over upper roofs.
    mesh.walked = walked_areas(sim_map)
    del raw_mesh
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
    resolved_hull = _resolve_hull_field(sim_map, hull_field, sim_cache)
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
    sdf_stand_j = jnp.asarray(bake_clearance_sdf(walk_stand, cell_size=cell_size), dtype=jnp.float32)
    sdf_crouch_j = jnp.asarray(bake_clearance_sdf(walk_crouch, cell_size=cell_size), dtype=jnp.float32)
    wall_flags_j = jnp.asarray((~walk_stand).astype(np.bool_), dtype=jnp.bool_)
    cover_flags_j = jnp.asarray(_build_cover_flags(walk_stand, resolved_sight), dtype=jnp.bool_)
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


def map_spec_from_world(
    sim_map: SimMap,
    *,
    hull_field: HullField | None = None,
    sight_field: SightField | None = None,
    collision_mesh: CollisionMesh | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    caps: BucketCaps | None = None,
    config: SimConfig | None = None,
    cell_size: float = CELL,
    shift_to_origin: bool = True,
    max_all_pairs_areas: int = DEFAULT_MAX_ALL_PAIRS_AREAS,
    blocked_links: Iterable[tuple[int, int]] | None = None,
    sim_cache: Path | None = None,
) -> MapSpec:
    """Build a bucketed GPU-ready :class:`MapSpec` from a ``SimMap`` and optional fields.

    Uses ``scipy.ndimage.distance_transform_edt`` (via :func:`bake_clearance_sdf`) at build
    time to bake stand and crouch 2D signed distance fields stored as ``float32`` arrays.
    When ``shift_to_origin`` is True (default), coordinates are shifted by ``-origin_xy`` so
    the grid starts at ``(0, 0)`` and runs directly in :func:`mapgen.sim.core.step.sim_step`.

    Any directed ``(src_area, dst_area)`` pairs in ``sim_map.blocked_links``, explicit
    ``blocked_links``, or sidecar files in ``sim_cache`` (``<map>.simhull.json`` and
    ``<map>.borderledges.json``) are excluded from the nav adjacency graph before computing
    reachable components and shortest-path routing matrices.
    """
    resolved_blocked_set = set(sim_map.blocked_links)
    if blocked_links is not None:
        resolved_blocked_set.update((int(src), int(dst)) for src, dst in blocked_links)
    if sim_cache is not None:
        resolved_blocked_set.update(
            load_blocked_links_sidecar(sim_cache, sim_map.map_name, nav_sha256=sim_map.nav_sha256)
        )
    resolved_blocked = frozenset(resolved_blocked_set)

    (
        floor_grid,
        free_grid,
        raw_origin,
        sdf_stand_j,
        sdf_crouch_j,
        wall_flags_j,
        cover_flags_j,
        resolved_sight,
        hull_from_simmesh,
    ) = _build_world_spatial_grids(
        sim_map,
        hull_field=hull_field,
        sight_field=sight_field,
        sim_cache=sim_cache,
        resolved_blocked=resolved_blocked,
        cell_size=cell_size,
    )
    origin_shift = raw_origin if shift_to_origin else np.zeros((2,), dtype=np.float32)

    num_doors, num_breakables = _count_doors_and_breakables(sim_map.doors)
    resolved_caps = (
        caps
        if caps is not None
        else bucket_caps_for(
            areas=len(sim_map.areas),
            edges=len(sim_map.edges),
            doors=num_doors,
            breakables=num_breakables,
            agents=num_agents,
            rays=num_rays,
        )
    )
    resolved_config = (
        config
        if config is not None
        else SimConfig(caps=resolved_caps, enable_rays=resolved_caps.rays > 0, enable_gear_toggles=True)
    )

    sight_bvh = _resolve_sight_bvh(
        sim_map,
        collision_mesh=collision_mesh,
        sim_cache=sim_cache,
        origin_shift=origin_shift,
        exclude_doors=num_doors > 0,
        exclude_breakables=num_breakables > 0,
    )
    if hull_from_simmesh:
        gc.collect()
        trim_heap()

    (
        area_id_to_idx,
        centers_pad,
        rects_pad,
        heights_pad,
        edge_src_pad,
        edge_dst_pad,
        edge_flags_pad,
        edge_src_raw,
        edge_dst_raw,
        edge_dist_raw,
        valid_edges,
    ) = _build_nav_arrays(
        sim_map.areas,
        sim_map.edges,
        resolved_blocked,
        resolved_caps,
        origin_shift,
    )
    num_areas = len(sim_map.areas)
    centers_valid = _snap_area_centers_to_standable(
        centers_pad[:num_areas],
        floor_grid=floor_grid,
        free_grid=free_grid,
        origin_xy=raw_origin,
        origin_shift=origin_shift,
        cell_size=cell_size,
    )
    if num_areas > 0:
        centers_pad[:num_areas] = centers_valid
    sight_table_j = jnp.asarray(_build_sight_table(sim_map, num_areas, resolved_caps.areas), dtype=jnp.bool_)
    obj_zones, spawn_zones, spawn_points, resupply_zones, rules = _build_zones_and_rules(
        sim_map,
        area_id_to_idx,
        centers_valid,
        origin_shift,
        num_areas=num_areas,
        num_spawn_slots=max(DEFAULT_AGENTS // 2, resolved_caps.agents // 2),
        floor_grid=floor_grid,
        free_grid=free_grid,
        origin_xy=raw_origin,
        cell_size=cell_size,
    )
    hull_grid_j = jnp.asarray(floor_grid, dtype=jnp.float32)
    hull_free_j = None if free_grid is None else jnp.asarray(free_grid, dtype=jnp.float32)
    del floor_grid, free_grid
    if hull_from_simmesh:
        gc.collect()
        trim_heap()
    target_indices = (
        _collect_nav_target_indices(
            centers_valid,
            obj_zones,
            spawn_zones,
            edge_src=edge_src_raw,
            edge_dst=edge_dst_raw,
        )
        if num_areas > max_all_pairs_areas
        else None
    )
    walk_next_j, walk_dist_j = _compute_walk_matrices_jax(
        num_areas,
        edge_src_raw,
        edge_dst_raw,
        edge_dist_raw,
        resolved_caps.areas,
        max_all_pairs_areas=max_all_pairs_areas,
        target_indices=target_indices,
    )
    weapon_tables = _build_ballistics_from_weapon_stats(resolve_weapon_stats_doc(weapon_stats_doc))
    door_bounds, door_valid, door_player_openable, brk_bounds, brk_kind, brk_valid = _build_door_and_breakable_arrays(
        sim_map.doors,
        resolved_caps,
        origin_shift,
    )

    tables = SimStaticTables(
        area_centers=jnp.asarray(centers_pad, dtype=jnp.float32),
        area_rects=jnp.asarray(rects_pad, dtype=jnp.float32),
        area_heights=jnp.asarray(heights_pad, dtype=jnp.float32),
        edge_src=jnp.asarray(edge_src_pad, dtype=jnp.int32),
        edge_dst=jnp.asarray(edge_dst_pad, dtype=jnp.int32),
        edge_flags=jnp.asarray(edge_flags_pad, dtype=jnp.int16),
        walk_next=walk_next_j,
        walk_dist=walk_dist_j,
        num_areas=jnp.asarray(num_areas, dtype=jnp.int32),
        num_edges=jnp.asarray(valid_edges, dtype=jnp.int32),
        num_doors=jnp.asarray(num_doors, dtype=jnp.int32),
        num_breakables=jnp.asarray(num_breakables, dtype=jnp.int32),
        hull_grid=hull_grid_j,
        hull_free=hull_free_j,
        hull_sdf_stand=sdf_stand_j,
        hull_sdf_crouch=sdf_crouch_j,
        sight_grid=None if resolved_sight is None else jnp.asarray(resolved_sight.solid, dtype=jnp.uint32),
        sight_table=sight_table_j,
        weapon_tables=weapon_tables,
        objective_zones=jnp.asarray(obj_zones, dtype=jnp.float32),
        spawn_zones=jnp.asarray(spawn_zones, dtype=jnp.float32),
        resupply_zones=jnp.asarray(resupply_zones, dtype=jnp.float32),
        door_bounds=None if door_bounds is None else jnp.asarray(door_bounds, dtype=jnp.float32),
        door_valid=None if door_valid is None else jnp.asarray(door_valid, dtype=jnp.bool_),
        door_player_openable=(
            None if door_player_openable is None else jnp.asarray(door_player_openable, dtype=jnp.bool_)
        ),
        breakable_bounds=None if brk_bounds is None else jnp.asarray(brk_bounds, dtype=jnp.float32),
        breakable_kind=None if brk_kind is None else jnp.asarray(brk_kind, dtype=jnp.int8),
        breakable_valid=None if brk_valid is None else jnp.asarray(brk_valid, dtype=jnp.bool_),
        sight_bvh=sight_bvh,
        spawn_points=jnp.asarray(spawn_points, dtype=jnp.float32),
    )

    return MapSpec(
        map_name=sim_map.map_name,
        tables=tables,
        config=resolved_config,
        rules=rules,
        origin_xy=jnp.asarray(raw_origin, dtype=jnp.float32),
        cell_size=float(cell_size),
        wall_flags=wall_flags_j,
        cover_flags=cover_flags_j,
        valid_area_count=num_areas,
        valid_edge_count=valid_edges,
        valid_door_count=num_doors,
        valid_breakable_count=num_breakables,
    )


def map_spec_from_simmap(
    sim_map: SimMap,
    *,
    collision_mesh: CollisionMesh | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    caps: BucketCaps | None = None,
    config: SimConfig | None = None,
    cell_size: float = CELL,
    shift_to_origin: bool = True,
    max_all_pairs_areas: int = DEFAULT_MAX_ALL_PAIRS_AREAS,
    blocked_links: Iterable[tuple[int, int]] | None = None,
    sim_cache: Path | None = None,
) -> MapSpec:
    """Convenience wrapper converting a ``SimMap`` (using its attached hull/sight fields if any)."""
    return map_spec_from_world(
        sim_map,
        hull_field=sim_map.hull_field,
        sight_field=None if sim_map.hull_field is None else sim_map.hull_field.sight,
        collision_mesh=collision_mesh,
        weapon_stats_doc=weapon_stats_doc,
        num_agents=num_agents,
        num_rays=num_rays,
        caps=caps,
        config=config,
        cell_size=cell_size,
        shift_to_origin=shift_to_origin,
        max_all_pairs_areas=max_all_pairs_areas,
        blocked_links=blocked_links,
        sim_cache=sim_cache,
    )


__all__ = [
    "DEFAULT_MAX_ALL_PAIRS_AREAS",
    "DEFAULT_WEAPON_STATS_PATH",
    "DEFAULT_WEAPON_TIMINGS_PATH",
    "EDGE_FLAG_DROP",
    "EDGE_FLAG_INFERRED",
    "EDGE_FLAG_JUMP",
    "EDGE_FLAG_LADDER",
    "EDGE_FLAG_STOCK_BOTS",
    "EDGE_FLAG_WALK",
    "FLOOR_LAYER_MERGE_Z",
    "USE_DEFAULT_WEAPON_STATS",
    "WEAPON_OBS_COLUMNS",
    "MapSpec",
    "default_game_weapon_stats_doc",
    "default_game_weapon_timings_doc",
    "extract_weapon_row",
    "load_blocked_links_sidecar",
    "map_spec_from_simmap",
    "map_spec_from_world",
    "resolve_weapon_stats_doc",
]
