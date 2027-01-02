"""Offline bridge from real ``SimMap`` / ``HullField`` / ``SightField`` worlds to ``core`` tables.

Converts parsed BSP/nav simulator maps and optional collision, sight, and weapon stat tables
into power-of-two bucketed :class:`~mapgen.sim.core.state.SimStaticTables`, :class:`SimConfig`,
and :class:`ObjectiveRules` bundled in :class:`MapSpec`.

All distance-transform SDF baking and shortest-path precomputation run in pure NumPy/SciPy at
build time, storing strictly ``float32`` / ``int32`` / ``int16`` / ``int8`` / ``bool`` arrays
for runtime execution on :mod:`mapgen.sim.core.step`.

This module performs no JAX array allocation at import time and serves as the stable
public facade over :mod:`mapgen.sim.core.map_bridge_hull`,
:mod:`mapgen.sim.core.map_bridge_nav`, and :mod:`mapgen.sim.core.map_bridge_weapons`.
"""

from __future__ import annotations

import functools
import gc
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.map_bridge_hull import (
    _CROUCH_CLEARANCE,  # noqa: F401
    _FALLBACK_BORDER_CELLS,  # noqa: F401
    _HULL_TILE_CELLS,  # noqa: F401
    _LOW_COVER_EYE_Z,  # noqa: F401
    _LOW_COVER_MAX_Z,  # noqa: F401
    _SIMMESH_SUFFIX,
    _STAND_CLEARANCE,  # noqa: F401
    _STANDABLE_SNAP_MAX_ABOVE_Z,  # noqa: F401
    _STANDABLE_SNAP_MAX_BELOW_Z,  # noqa: F401
    _STANDABLE_SNAP_MAX_RADIUS,  # noqa: F401
    _STOREY_MATCH_TOL_Z,  # noqa: F401
    FLOOR_LAYER_MERGE_Z,
    _area_bounds_xy,  # noqa: F401
    _bfs_same_room_candidates_np,  # noqa: F401
    _bridge_open_nav_links,  # noqa: F401
    _build_cover_flags,  # noqa: F401
    _build_tiled_hull_field,  # noqa: F401
    _build_world_spatial_grids,
    _cell_standable_floor_in_band,  # noqa: F401
    _closest_walkable_to,  # noqa: F401
    _collect_stage_floor_points,  # noqa: F401
    _eval_area_z,  # noqa: F401
    _extract_hull_grids,  # noqa: F401
    _extract_hull_grids_with_free,  # noqa: F401
    _filter_hull_passable_links,
    _fit_area_plane,  # noqa: F401
    _footprint_fits_on_floor,  # noqa: F401
    _hullfield_footprint_fits_np,  # noqa: F401
    _insert_floor_patch,  # noqa: F401
    _rasterize_areas_grid,  # noqa: F401
    _rasterize_link_strip,  # noqa: F401
    _resolve_hull_field,  # noqa: F401
    _snap_area_centers_to_standable,
    _snap_local_point_to_floor,  # noqa: F401
    _snap_point_to_standable_np,  # noqa: F401
    _stamp_box_floor,  # noqa: F401
    _walkable_mask_for_local_points,  # noqa: F401
)
from mapgen.sim.core.map_bridge_nav import (
    _BLOCKED_LINKS_SUFFIXES,  # noqa: F401
    _BORDER_LEDGES_SUFFIX,  # noqa: F401
    _EDGE_KIND_BITS,  # noqa: F401
    _HULL_LINKS_SUFFIX,  # noqa: F401
    _JIT_SCATTER_WALK_DIST,  # noqa: F401
    _JIT_SCATTER_WALK_NEXT,  # noqa: F401
    _Z_DISTANCE_WEIGHT,  # noqa: F401
    DEFAULT_EXTRA_ROUTED_ORDER_AREAS,
    DEFAULT_MAX_ALL_PAIRS_AREAS,
    EDGE_FLAG_DROP,
    EDGE_FLAG_INFERRED,
    EDGE_FLAG_JUMP,
    EDGE_FLAG_LADDER,
    EDGE_FLAG_STOCK_BOTS,
    EDGE_FLAG_WALK,
    _build_door_and_breakable_arrays,
    _build_nav_arrays,
    _build_nav_reachability,  # noqa: F401
    _build_spawn_slots,  # noqa: F401
    _build_zones_and_rules,
    _collect_nav_target_indices,  # noqa: F401
    _compute_compact_walk_matrices,
    _compute_walk_matrices,  # noqa: F401
    _compute_walk_matrices_jax,  # noqa: F401
    _compute_walk_matrices_with_hints,
    _count_doors_and_breakables,
    _forward_reachable,  # noqa: F401
    _is_exact_int,  # noqa: F401
    _pad_nav_edges,
    _pick_nearest_area,  # noqa: F401
    _read_blocked_links_file,  # noqa: F401
    _resolve_nav_targets_and_objective_areas,
    _ring_grid_offsets,  # noqa: F401
    _scatter_walk_dist_impl,  # noqa: F401
    _scatter_walk_next_impl,  # noqa: F401
    _Sparse2DHint,
    _try_append_spawn_slot,  # noqa: F401
    _validate_blocked_document,  # noqa: F401
    _weighted_d2,  # noqa: F401
    _zone_center,  # noqa: F401
    build_area_spatial_grid,
    load_blocked_links_sidecar,
)
from mapgen.sim.core.map_bridge_weapons import (
    _DEFAULT_BOLT_COCKING_TIME,  # noqa: F401
    _DEFAULT_DRAW_TIME,  # noqa: F401
    _DEFAULT_DRY_RELOAD,  # noqa: F401
    _DEFAULT_FALLOFF_END,  # noqa: F401
    _DEFAULT_FALLOFF_START,  # noqa: F401
    _DEFAULT_PUMP_COCKING_TIME,  # noqa: F401
    _DEFAULT_RECOIL_PITCH,  # noqa: F401
    _DEFAULT_RECOIL_RECOVER,  # noqa: F401
    _DEFAULT_RECOIL_YAW,  # noqa: F401
    _DEFAULT_SIGHTS_TIME,  # noqa: F401
    _DEFAULT_SPREAD_ADS,  # noqa: F401
    _DEFAULT_SPREAD_HIP,  # noqa: F401
    _DEFAULT_SPREAD_PER_SHOT,  # noqa: F401
    _DEFAULT_SPREAD_RECOVER,  # noqa: F401
    _DEFAULT_SUPPRESSION,  # noqa: F401
    _DEFAULT_TACTICAL_RELOAD,  # noqa: F401
    _HIP_SPREAD_SCALE,  # noqa: F401
    DEFAULT_LAUNCHER_TABLE_PATH,
    DEFAULT_WEAPON_STATS_PATH,
    DEFAULT_WEAPON_TIMINGS_PATH,
    USE_DEFAULT_WEAPON_STATS,
    _build_ballistics_from_weapon_stats,
    _cocking_seconds_for,  # noqa: F401
    _extract_range_max_abs,  # noqa: F401
    _extract_range_mean,  # noqa: F401
    _extract_spread_deg,  # noqa: F401
    _extract_weapon_row,  # noqa: F401
    _interp_curve,  # noqa: F401
    _load_default_launcher_table_cached,  # noqa: F401
    _load_default_weapon_stats_cached,  # noqa: F401
    _load_default_weapon_timings_cached,  # noqa: F401
    _resolve_fire_interval,  # noqa: F401
    _safe_float,  # noqa: F401
    _sorted_distance_values,  # noqa: F401
    _weapon_flag_enabled,  # noqa: F401
    build_launcher_tables,
    default_game_launcher_table_doc,
    default_game_weapon_stats_doc,
    default_game_weapon_switch_doc,
    default_game_weapon_timings_doc,
    extract_weapon_row,
    resolve_weapon_stats_doc,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.rays_pallas import HULL_RAY_PACKED_NAN, pack_hull_ray_grid
from mapgen.sim.core.sight import DEFAULT_FULL_LIGHT
from mapgen.sim.core.state import (
    DEFAULT_AGENTS,
    DEFAULT_RAYS,
    NO_INDEX,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    bucket_caps_for,
    is_packed_sight_table,
    pad_to_cap,
)
from mapgen.sim.core.step_obs import WEAPON_OBS_COLUMNS
from mapgen.sim.foliage import SUFFIX as FOLIAGE_SUFFIX
from mapgen.sim.foliage import FoliageError, bsp_digest, load_foliage
from mapgen.sim.hullfield import CELL, HullField
from mapgen.sim.map import SimMap
from mapgen.sim.regions import RegionError, read_mesh
from mapgen.sim.sightfield import SightField
from mapgen.workerpool import trim_heap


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
    source_digest: str | None = None


@dataclass(frozen=True, slots=True)
class _PackedBoolHint:
    """Precomputed bit-packed ``uint8`` buffer for direct ``$packed_bool`` serialization."""

    packed: npt.NDArray[np.uint8]
    shape: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _MapSpecCacheHints:
    """Optional precomputed compressed representations produced during cold ``MapSpec`` build."""

    walk_next: _Sparse2DHint | None = None
    walk_dist: _Sparse2DHint | None = None
    sight_table: _PackedBoolHint | None = None


def _put_array(
    arr: Any,
    dtype: Any,
    device: jax.Device | None,
) -> jax.Array:
    """Wrap ``arr`` as a JAX array on ``device`` (or default device when ``device`` is None)."""
    if device is not None:
        return jax.device_put(np.asarray(arr, dtype=dtype), device)
    return jnp.asarray(arr, dtype=dtype)


def _build_sight_table_packed_u8(
    sim_map: SimMap,
    num_areas: int,
    area_cap: int,
) -> npt.NDArray[np.uint8]:
    """Build MSB-first bit-packed ``uint8[area_cap, area_cap // 8]`` visibility table without dense unpacking."""
    row_bytes = area_cap // 8
    packed_out = np.zeros((area_cap, row_bytes), dtype=np.uint8)
    if num_areas > 0:
        packed = sim_map.ray_visibility if sim_map.ray_visibility is not None else sim_map.visibility
        arr = np.asarray(packed)
        n_bytes = (num_areas + 7) // 8
        if arr.ndim == 2 and arr.shape[0] >= num_areas and arr.shape[1] >= n_bytes:
            packed_out[:num_areas, :n_bytes] = arr[:num_areas, :n_bytes].astype(np.uint8, copy=False)
            rem = num_areas % 8
            if rem:
                tail_mask = np.uint8((0xFF << (8 - rem)) & 0xFF)
                packed_out[:num_areas, n_bytes - 1] &= tail_mask
        else:
            full_bytes = num_areas // 8
            if full_bytes > 0:
                packed_out[:num_areas, :full_bytes] = np.uint8(0xFF)
            rem = num_areas % 8
            if rem:
                packed_out[:num_areas, full_bytes] = np.uint8((0xFF << (8 - rem)) & 0xFF)
        idx = np.arange(num_areas, dtype=np.int32)
        packed_out[idx, idx >> 3] |= (np.uint8(0x80) >> (idx & 7).astype(np.uint8)).astype(np.uint8)
    return packed_out


def _build_sight_table_with_packed(
    sim_map: SimMap,
    num_areas: int,
    area_cap: int,
) -> tuple[npt.NDArray[np.bool_], _PackedBoolHint | None]:
    """Unpack packed visibility matrix into ``bool[cap, cap]`` while retaining bit-packed ``uint8`` hint."""
    if area_cap >= 8 and area_cap % 8 == 0:
        packed_out = _build_sight_table_packed_u8(sim_map, num_areas, area_cap)
        out = np.unpackbits(packed_out, axis=1).view(np.bool_)
        return out, _PackedBoolHint(packed=packed_out.ravel(), shape=(area_cap, area_cap))

    out = np.zeros((area_cap, area_cap), dtype=np.bool_)
    if num_areas <= 0:
        return out, None
    packed = sim_map.ray_visibility if sim_map.ray_visibility is not None else sim_map.visibility
    arr = np.asarray(packed)
    if arr.ndim == 2 and arr.shape[0] >= num_areas and arr.shape[1] > 0:
        bits = np.unpackbits(arr[:num_areas].astype(np.uint8), axis=1)[:, :num_areas]
        out[:num_areas, :num_areas] = bits.astype(np.bool_)
    else:
        out[:num_areas, :num_areas] = True
    idx = np.arange(num_areas, dtype=np.int32)
    out[idx, idx] = True
    return out, None


def _build_sight_table_device(
    sim_map: SimMap,
    num_areas: int,
    area_cap: int,
    *,
    max_all_pairs_areas: int,
    device: jax.Device | None,
) -> tuple[jax.Array, _PackedBoolHint | None]:
    """Build dense ``bool`` (small maps) or bit-packed ``uint8`` (large maps) ``sight_table`` on ``device``."""
    if num_areas > max_all_pairs_areas and area_cap >= 8 and area_cap % 8 == 0:
        sight_table_u8 = _build_sight_table_packed_u8(sim_map, num_areas, area_cap)
        sight_table_j = _put_array(sight_table_u8, np.uint8, device)
        del sight_table_u8
        return sight_table_j, None
    sight_table_np, sight_packed_hint = _build_sight_table_with_packed(sim_map, num_areas, area_cap)
    sight_table_j = _put_array(sight_table_np, np.bool_, device)
    del sight_table_np
    return sight_table_j, sight_packed_hint


def _build_walk_tables_device(
    num_areas: int,
    edge_src_raw: npt.NDArray[np.int32],
    edge_dst_raw: npt.NDArray[np.int32],
    edge_dist_raw: npt.NDArray[np.float32],
    area_cap: int,
    *,
    max_all_pairs_areas: int,
    all_target_indices: Sequence[int],
    device: jax.Device | None,
    collect_cache_hints: bool,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None, _Sparse2DHint | None, _Sparse2DHint | None]:
    """Build dense (small maps) or compact (large maps) walk routing tables on ``device``."""
    if num_areas > max_all_pairs_areas:
        walk_next_j, walk_dist_j, walk_target_col_j, walk_target_areas_j = _compute_compact_walk_matrices(
            num_areas,
            edge_src_raw,
            edge_dst_raw,
            edge_dist_raw,
            area_cap,
            target_indices=all_target_indices,
            device=device,
        )
        return walk_next_j, walk_dist_j, walk_target_col_j, walk_target_areas_j, None, None
    walk_next_j, walk_dist_j, walk_next_hint, walk_dist_hint = _compute_walk_matrices_with_hints(
        num_areas,
        edge_src_raw,
        edge_dst_raw,
        edge_dist_raw,
        area_cap,
        max_all_pairs_areas=max_all_pairs_areas,
        target_indices=None,
        device=device,
        collect_hints=collect_cache_hints,
    )
    return walk_next_j, walk_dist_j, None, None, walk_next_hint, walk_dist_hint


def _build_sight_table(
    sim_map: SimMap,
    num_areas: int,
    area_cap: int,
) -> npt.NDArray[np.bool_]:
    """Unpack packed visibility matrix (preferring BSP ray visibility) and pad to ``[cap, cap]``."""
    out, _ = _build_sight_table_with_packed(sim_map, num_areas, area_cap)
    return out


def _build_area_light(
    sim_map: SimMap,
    num_areas: int,
    area_cap: int,
) -> npt.NDArray[np.float32]:
    """Pack per-area eye light levels into ``float32[cap]``, defaulting to full light when absent."""
    full = np.float32(DEFAULT_FULL_LIGHT)
    if num_areas <= 0:
        return np.full((area_cap,), full, dtype=np.float32)
    raw = np.asarray([max(0.0, float(area.light)) for area in sim_map.areas[:num_areas]], dtype=np.float32)
    if not bool(np.any(raw > np.float32(0.0))):
        return np.full((area_cap,), full, dtype=np.float32)
    return pad_to_cap(raw, area_cap, axis=0, fill_value=float(full)).astype(np.float32)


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


def _preload_simmesh_raw_mesh(
    sim_map: SimMap,
    *,
    hull_field: HullField | None,
    sim_cache: Path | None,
) -> CollisionMesh | None:
    """Load ``<map>.simmesh.npz`` once when needed by both hull-field and sight-BVH builders."""
    if hull_field is not None or sim_map.hull_field is not None or sim_cache is None or not sim_map.areas:
        return None
    if not sim_map.map_name or Path(sim_map.map_name).name != sim_map.map_name:
        return None
    simmesh_path = Path(sim_cache) / f"{sim_map.map_name}{_SIMMESH_SUFFIX}"
    if not simmesh_path.is_file():
        return None
    try:
        return read_mesh(simmesh_path)
    except (RegionError, OSError, KeyError, ValueError):
        return None


def _resolve_sight_bvh(
    sim_map: SimMap,
    *,
    collision_mesh: CollisionMesh | None,
    sim_cache: Path | None,
    origin_shift: npt.NDArray[np.float32],
    exclude_doors: bool,
    exclude_breakables: bool,
    raw_mesh: CollisionMesh | None = None,
) -> SightBVH | None:
    """Resolve static 3D sight BVH from explicit mesh, preloaded ``raw_mesh``, ``.simmesh.npz``, or BSP fallback."""
    if collision_mesh is not None:
        return _build_sight_bvh_from_collision_mesh(
            collision_mesh,
            origin_shift,
            exclude_doors=exclude_doors,
            exclude_breakables=exclude_breakables,
        )
    if raw_mesh is not None:
        return _build_sight_bvh_from_collision_mesh(
            raw_mesh,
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


logger = logging.getLogger(__name__)


@functools.cache
def _warn_missing_foliage(foliage_path: Path) -> None:
    """Warn once per missing ``.simfoliage.json`` sidecar path."""
    logger.warning(
        "%s: missing, so no plant hides anybody on this map; scripts/sim/export-foliage.py writes it",
        foliage_path,
    )


def _load_foliage_sidecar(
    sim_cache: Path,
    map_name: str,
    *,
    bsp_path: Path | None = None,
) -> npt.NDArray[np.float32] | None:
    """Load plant spheres ``float32[F, 4]`` from ``<map_name>.simfoliage.json`` when present."""
    if not map_name or Path(map_name).name != map_name or map_name in {".", ".."}:
        return None
    foliage_path = Path(sim_cache) / f"{map_name}{FOLIAGE_SUFFIX}"
    if not foliage_path.is_file():
        _warn_missing_foliage(foliage_path)
        return None
    stamp_path = Path(sim_cache) / f"{map_name}.simmap.simsrc.json"
    digest: str | None = None
    if stamp_path.is_file():
        stamp_doc = json.loads(stamp_path.read_text(encoding="utf-8"))
        if isinstance(stamp_doc, dict) and isinstance(stamp_doc.get("bsp_sha256"), str):
            digest = stamp_doc["bsp_sha256"]
    elif bsp_path is not None and bsp_path.is_file():
        digest = bsp_digest(bsp_path)
    if digest is None:
        raise FoliageError(f"{foliage_path}: cannot verify map digest without {stamp_path.name} or BSP file")
    balls = load_foliage(foliage_path, digest).balls
    if balls.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)
    valid = (balls[:, 3] > np.float32(0.0)) & (balls[:, 4] > np.float32(0.0))
    kept = balls[valid, :4]
    return kept.astype(np.float32, copy=True) if kept.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)


def _resolve_foliage_spheres(
    sim_map: SimMap,
    *,
    foliage_spheres: npt.ArrayLike | None,
    resolved_sight: SightField | None,
    sim_cache: Path | None,
    origin_shift: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32] | None:
    """Resolve map-local ``float32[F, 4]`` ``(x, y, z, radius)`` plant spheres, or ``None`` if absent."""
    raw: npt.NDArray[np.float32] | None = None
    if foliage_spheres is not None:
        arr = np.asarray(foliage_spheres, dtype=np.float32)
        if arr.size == 0:
            raw = np.zeros((0, 4), dtype=np.float32)
        else:
            if arr.ndim != 2 or arr.shape[1] not in (4, 5):
                raise ValueError(f"foliage_spheres must have shape [F, 4] or [F, 5], got {arr.shape}")
            valid = arr[:, 3] > np.float32(0.0)
            if arr.shape[1] == 5:
                valid = valid & (arr[:, 4] > np.float32(0.0))
            kept = arr[valid, :4]
            raw = kept.astype(np.float32, copy=True) if kept.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)
    elif resolved_sight is not None and resolved_sight.veils is not None:
        balls = np.asarray(resolved_sight.veils.balls, dtype=np.float32).reshape(-1, 5)
        valid = (balls[:, 3] > np.float32(0.0)) & (balls[:, 4] > np.float32(0.0))
        kept = balls[valid, :4]
        raw = kept.astype(np.float32, copy=True) if kept.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)
    elif sim_cache is not None:
        raw = _load_foliage_sidecar(sim_cache, sim_map.map_name, bsp_path=sim_map.bsp_path)
    if raw is None:
        return None
    if raw.shape[0] == 0:
        return raw
    shifted = raw.copy()
    shifted[:, 0] -= np.float32(origin_shift[0])
    shifted[:, 1] -= np.float32(origin_shift[1])
    return shifted


def _resolve_blocked_links(
    sim_map: SimMap,
    blocked_links: Iterable[tuple[int, int]] | None,
    sim_cache: Path | None,
) -> frozenset[tuple[int, int]]:
    """Combine inline, explicit, and sidecar blocked nav links into one frozen set."""
    resolved_blocked_set = set(sim_map.blocked_links)
    if blocked_links is not None:
        resolved_blocked_set.update((int(src), int(dst)) for src, dst in blocked_links)
    if sim_cache is not None:
        resolved_blocked_set.update(
            load_blocked_links_sidecar(sim_cache, sim_map.map_name, nav_sha256=sim_map.nav_sha256)
        )
    return frozenset(resolved_blocked_set)


def _snap_and_filter_nav(
    *,
    centers_pad: npt.NDArray[np.float32],
    edge_src_pad: npt.NDArray[np.int32],
    edge_dst_pad: npt.NDArray[np.int32],
    edge_flags_pad: npt.NDArray[np.int16],
    edge_src_raw: npt.NDArray[np.int32],
    edge_dst_raw: npt.NDArray[np.int32],
    edge_flags_raw: npt.NDArray[np.int16],
    edge_dist_raw: npt.NDArray[np.float32],
    num_areas: int,
    valid_edges: int,
    edge_cap: int,
    floor_grid: npt.NDArray[np.float32],
    free_grid: npt.NDArray[np.float32] | None,
    raw_origin: npt.NDArray[np.float32],
    origin_shift: npt.NDArray[np.float32],
    cell_size: float,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int16],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    int,
]:
    """Snap non-standable area centers and filter unpassable hull links."""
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
    if free_grid is not None and valid_edges > 0 and num_areas > 0:
        keep_edges = _filter_hull_passable_links(
            centers_valid,
            edge_src_raw,
            edge_dst_raw,
            edge_flags_raw,
            ladder_flag=EDGE_FLAG_LADDER,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=raw_origin,
            origin_shift=origin_shift,
            cell_size=cell_size,
        )
        if not bool(np.all(keep_edges)):
            edge_src_raw = edge_src_raw[keep_edges]
            edge_dst_raw = edge_dst_raw[keep_edges]
            edge_flags_raw = edge_flags_raw[keep_edges]
            edge_dist_raw = edge_dist_raw[keep_edges]
            valid_edges = int(edge_src_raw.size)
            edge_src_pad, edge_dst_pad, edge_flags_pad = _pad_nav_edges(
                edge_src_raw,
                edge_dst_raw,
                edge_flags_raw,
                edge_cap,
            )
    return (
        centers_valid,
        edge_src_pad,
        edge_dst_pad,
        edge_flags_pad,
        edge_src_raw,
        edge_dst_raw,
        edge_dist_raw,
        valid_edges,
    )


def _map_spec_from_world_with_hints(
    sim_map: SimMap,
    *,
    hull_field: HullField | None = None,
    sight_field: SightField | None = None,
    collision_mesh: CollisionMesh | None = None,
    foliage_spheres: npt.ArrayLike | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    caps: BucketCaps | None = None,
    config: SimConfig | None = None,
    cell_size: float = CELL,
    shift_to_origin: bool = True,
    max_all_pairs_areas: int = DEFAULT_MAX_ALL_PAIRS_AREAS,
    extra_routed_order_areas: int = DEFAULT_EXTRA_ROUTED_ORDER_AREAS,
    blocked_links: Iterable[tuple[int, int]] | None = None,
    sim_cache: Path | None = None,
    device: jax.Device | None = None,
    collect_cache_hints: bool = False,
) -> tuple[MapSpec, _MapSpecCacheHints]:
    """Build a :class:`MapSpec` directly on ``device`` and optionally return compressed cache hints."""
    resolved_blocked = _resolve_blocked_links(sim_map, blocked_links, sim_cache)
    preloaded_raw_mesh = _preload_simmesh_raw_mesh(sim_map, hull_field=hull_field, sim_cache=sim_cache)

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
        raw_mesh=preloaded_raw_mesh,
        device=device,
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

    device_ctx = jax.default_device(device) if device is not None else nullcontext()
    with device_ctx:
        sight_bvh = _resolve_sight_bvh(
            sim_map,
            collision_mesh=collision_mesh,
            sim_cache=sim_cache,
            origin_shift=origin_shift,
            exclude_doors=num_doors > 0,
            exclude_breakables=num_breakables > 0,
            raw_mesh=preloaded_raw_mesh,
        )
    del preloaded_raw_mesh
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
        edge_flags_raw,
        edge_dist_raw,
        valid_edges,
    ) = _build_nav_arrays(sim_map.areas, sim_map.edges, resolved_blocked, resolved_caps, origin_shift)
    num_areas = len(sim_map.areas)
    (
        centers_valid,
        edge_src_pad,
        edge_dst_pad,
        edge_flags_pad,
        edge_src_raw,
        edge_dst_raw,
        edge_dist_raw,
        valid_edges,
    ) = _snap_and_filter_nav(
        centers_pad=centers_pad,
        edge_src_pad=edge_src_pad,
        edge_dst_pad=edge_dst_pad,
        edge_flags_pad=edge_flags_pad,
        edge_src_raw=edge_src_raw,
        edge_dst_raw=edge_dst_raw,
        edge_flags_raw=edge_flags_raw,
        edge_dist_raw=edge_dist_raw,
        num_areas=num_areas,
        valid_edges=valid_edges,
        edge_cap=resolved_caps.edges,
        floor_grid=floor_grid,
        free_grid=free_grid,
        raw_origin=raw_origin,
        origin_shift=origin_shift,
        cell_size=cell_size,
    )
    sight_table_j, sight_packed_hint = _build_sight_table_device(
        sim_map,
        num_areas,
        resolved_caps.areas,
        max_all_pairs_areas=max_all_pairs_areas,
        device=device,
    )
    area_light_j = _put_array(_build_area_light(sim_map, num_areas, resolved_caps.areas), np.float32, device)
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
    hull_grid_j = _put_array(floor_grid, np.float32, device)
    hull_free_j = None if free_grid is None else _put_array(free_grid, np.float32, device)
    hull_ray_packed_np = pack_hull_ray_grid(floor_grid, free_grid)
    hull_ray_packed_j = None if hull_ray_packed_np is None else _put_array(hull_ray_packed_np, np.int32, device)
    area_grid_np, area_grid_meta_np = build_area_spatial_grid(centers_pad, num_areas)
    area_grid_j = _put_array(area_grid_np, np.int32, device)
    area_grid_meta_j = _put_array(area_grid_meta_np, np.float32, device)
    del floor_grid, free_grid, hull_ray_packed_np, area_grid_np, area_grid_meta_np
    if hull_from_simmesh:
        gc.collect()
        trim_heap()
    objective_area_idx, objective_area_mask, all_target_indices = _resolve_nav_targets_and_objective_areas(
        sim_map,
        area_id_to_idx,
        centers_valid,
        obj_zones,
        spawn_zones,
        area_cap=resolved_caps.areas,
        edge_src=edge_src_raw,
        edge_dst=edge_dst_raw,
        extra_routed_areas=extra_routed_order_areas if num_areas > max_all_pairs_areas else 0,
    )
    walk_next_j, walk_dist_j, walk_target_col_j, walk_target_areas_j, walk_next_hint, walk_dist_hint = (
        _build_walk_tables_device(
            num_areas,
            edge_src_raw,
            edge_dst_raw,
            edge_dist_raw,
            resolved_caps.areas,
            max_all_pairs_areas=max_all_pairs_areas,
            all_target_indices=all_target_indices,
            device=device,
            collect_cache_hints=collect_cache_hints,
        )
    )
    with device_ctx:
        weapon_tables = _build_ballistics_from_weapon_stats(resolve_weapon_stats_doc(weapon_stats_doc))
    door_bounds, door_valid, door_player_openable, brk_bounds, brk_kind, brk_valid = _build_door_and_breakable_arrays(
        sim_map.doors,
        resolved_caps,
        origin_shift,
    )
    resolved_foliage = _resolve_foliage_spheres(
        sim_map,
        foliage_spheres=foliage_spheres,
        resolved_sight=resolved_sight,
        sim_cache=sim_cache,
        origin_shift=origin_shift,
    )

    tables = SimStaticTables(
        area_centers=_put_array(centers_pad, np.float32, device),
        area_rects=_put_array(rects_pad, np.float32, device),
        area_heights=_put_array(heights_pad, np.float32, device),
        edge_src=_put_array(edge_src_pad, np.int32, device),
        edge_dst=_put_array(edge_dst_pad, np.int32, device),
        edge_flags=_put_array(edge_flags_pad, np.int16, device),
        walk_next=walk_next_j,
        walk_dist=walk_dist_j,
        num_areas=_put_array(num_areas, np.int32, device),
        num_edges=_put_array(valid_edges, np.int32, device),
        num_doors=_put_array(num_doors, np.int32, device),
        num_breakables=_put_array(num_breakables, np.int32, device),
        hull_grid=hull_grid_j,
        hull_free=hull_free_j,
        hull_sdf_stand=sdf_stand_j,
        hull_sdf_crouch=sdf_crouch_j,
        sight_grid=None if resolved_sight is None else _put_array(resolved_sight.solid, np.uint32, device),
        sight_table=sight_table_j,
        weapon_tables=weapon_tables,
        objective_zones=_put_array(obj_zones, np.float32, device),
        spawn_zones=_put_array(spawn_zones, np.float32, device),
        resupply_zones=_put_array(resupply_zones, np.float32, device),
        door_bounds=None if door_bounds is None else _put_array(door_bounds, np.float32, device),
        door_valid=None if door_valid is None else _put_array(door_valid, np.bool_, device),
        door_player_openable=(
            None if door_player_openable is None else _put_array(door_player_openable, np.bool_, device)
        ),
        breakable_bounds=None if brk_bounds is None else _put_array(brk_bounds, np.float32, device),
        breakable_kind=None if brk_kind is None else _put_array(brk_kind, np.int8, device),
        breakable_valid=None if brk_valid is None else _put_array(brk_valid, np.bool_, device),
        sight_bvh=sight_bvh,
        spawn_points=_put_array(spawn_points, np.float32, device),
        objective_area_idx=_put_array(objective_area_idx, np.int32, device),
        objective_area_mask=_put_array(objective_area_mask, np.bool_, device),
        area_light=area_light_j,
        hull_ray_packed=hull_ray_packed_j,
        area_grid=area_grid_j,
        area_grid_meta=area_grid_meta_j,
        foliage_spheres=None if resolved_foliage is None else _put_array(resolved_foliage, np.float32, device),
        walk_target_col=walk_target_col_j,
        walk_target_areas=walk_target_areas_j,
    )

    spec = MapSpec(
        map_name=sim_map.map_name,
        tables=tables,
        config=resolved_config,
        rules=rules,
        origin_xy=_put_array(raw_origin, np.float32, device),
        cell_size=float(cell_size),
        wall_flags=wall_flags_j,
        cover_flags=cover_flags_j,
        valid_area_count=num_areas,
        valid_edge_count=valid_edges,
        valid_door_count=num_doors,
        valid_breakable_count=num_breakables,
    )
    hints = (
        _MapSpecCacheHints(
            walk_next=walk_next_hint,
            walk_dist=walk_dist_hint,
            sight_table=sight_packed_hint,
        )
        if collect_cache_hints
        else _MapSpecCacheHints()
    )
    return spec, hints


def map_spec_from_world(
    sim_map: SimMap,
    *,
    hull_field: HullField | None = None,
    sight_field: SightField | None = None,
    collision_mesh: CollisionMesh | None = None,
    foliage_spheres: npt.ArrayLike | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    caps: BucketCaps | None = None,
    config: SimConfig | None = None,
    cell_size: float = CELL,
    shift_to_origin: bool = True,
    max_all_pairs_areas: int = DEFAULT_MAX_ALL_PAIRS_AREAS,
    extra_routed_order_areas: int = DEFAULT_EXTRA_ROUTED_ORDER_AREAS,
    blocked_links: Iterable[tuple[int, int]] | None = None,
    sim_cache: Path | None = None,
    device: jax.Device | None = None,
) -> MapSpec:
    """Build a bucketed GPU-ready :class:`MapSpec` from a ``SimMap`` and optional fields.

    Uses ``scipy.ndimage.distance_transform_edt`` (via :func:`bake_clearance_sdfs`) at build
    time to bake stand and crouch 2D signed distance fields stored as ``float32`` arrays.
    When ``shift_to_origin`` is True (default), coordinates are shifted by ``-origin_xy`` so
    the grid starts at ``(0, 0)`` and runs directly in :func:`mapgen.sim.core.step.sim_step`.

    Any directed ``(src_area, dst_area)`` pairs in ``sim_map.blocked_links``, explicit
    ``blocked_links``, or sidecar files in ``sim_cache`` (``<map>.simhull.json`` and
    ``<map>.borderledges.json``) are excluded from the nav adjacency graph before computing
    reachable components and shortest-path routing matrices.
    """
    spec, _ = _map_spec_from_world_with_hints(
        sim_map,
        hull_field=hull_field,
        sight_field=sight_field,
        collision_mesh=collision_mesh,
        foliage_spheres=foliage_spheres,
        weapon_stats_doc=weapon_stats_doc,
        num_agents=num_agents,
        num_rays=num_rays,
        caps=caps,
        config=config,
        cell_size=cell_size,
        shift_to_origin=shift_to_origin,
        max_all_pairs_areas=max_all_pairs_areas,
        extra_routed_order_areas=extra_routed_order_areas,
        blocked_links=blocked_links,
        sim_cache=sim_cache,
        device=device,
        collect_cache_hints=False,
    )
    return spec


def map_spec_from_simmap(
    sim_map: SimMap,
    *,
    collision_mesh: CollisionMesh | None = None,
    foliage_spheres: npt.ArrayLike | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    caps: BucketCaps | None = None,
    config: SimConfig | None = None,
    cell_size: float = CELL,
    shift_to_origin: bool = True,
    max_all_pairs_areas: int = DEFAULT_MAX_ALL_PAIRS_AREAS,
    extra_routed_order_areas: int = DEFAULT_EXTRA_ROUTED_ORDER_AREAS,
    blocked_links: Iterable[tuple[int, int]] | None = None,
    sim_cache: Path | None = None,
    device: jax.Device | None = None,
) -> MapSpec:
    """Convenience wrapper converting a ``SimMap`` (using its attached hull/sight fields if any)."""
    return map_spec_from_world(
        sim_map,
        hull_field=sim_map.hull_field,
        sight_field=None if sim_map.hull_field is None else sim_map.hull_field.sight,
        collision_mesh=collision_mesh,
        foliage_spheres=foliage_spheres,
        weapon_stats_doc=weapon_stats_doc,
        num_agents=num_agents,
        num_rays=num_rays,
        caps=caps,
        config=config,
        cell_size=cell_size,
        shift_to_origin=shift_to_origin,
        max_all_pairs_areas=max_all_pairs_areas,
        extra_routed_order_areas=extra_routed_order_areas,
        blocked_links=blocked_links,
        sim_cache=sim_cache,
        device=device,
    )


@dataclass(frozen=True, slots=True)
class CommonMapPadTarget:
    """Common target shapes and optional unified rules for lazy on-demand map padding."""

    caps: BucketCaps
    optional_field_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    sight_bvh_shape: tuple[int, int, int] | None = None
    unified_rules: ObjectiveRules | None = None
    walk_cols: int | None = None
    sight_table_packed: bool = False


_OPTIONAL_PAD_FILL_VALUES: Final[tuple[tuple[str, float | int | bool], ...]] = (
    ("hull_grid", float("nan")),
    ("hull_free", float("nan")),
    ("hull_sdf_stand", -float(CELL)),
    ("hull_sdf_crouch", -float(CELL)),
    ("sight_grid", False),
    ("sight_table", False),
    ("objective_zones", 0.0),
    ("spawn_zones", 0.0),
    ("resupply_zones", 0.0),
    ("door_bounds", 0.0),
    ("door_valid", False),
    ("door_player_openable", False),
    ("breakable_bounds", 0.0),
    ("breakable_kind", 0),
    ("breakable_valid", False),
    ("spawn_points", 0.0),
    ("objective_area_idx", NO_INDEX),
    ("objective_area_mask", False),
    ("area_light", float(DEFAULT_FULL_LIGHT)),
    ("hull_ray_packed", HULL_RAY_PACKED_NAN),
    ("area_grid", NO_INDEX),
    ("area_grid_meta", 0.0),
    ("foliage_spheres", 0.0),
)
_OPTIONAL_PAD_FILL_MAP: Final[dict[str, float | int | bool]] = dict(_OPTIONAL_PAD_FILL_VALUES)


def _optional_pad_min_shapes(max_caps: BucketCaps) -> dict[str, tuple[int, ...]]:
    """Return minimum padded shapes enforced by ``max_caps`` for optional static table fields."""
    return {
        "sight_table": (max_caps.areas, max_caps.areas),
        "door_bounds": (max_caps.doors, 6),
        "door_valid": (max_caps.doors,),
        "door_player_openable": (max_caps.doors,),
        "breakable_bounds": (max_caps.breakables, 6),
        "breakable_kind": (max_caps.breakables,),
        "breakable_valid": (max_caps.breakables,),
        "objective_area_mask": (1, max_caps.areas),
        "area_light": (max_caps.areas,),
    }


@functools.partial(jax.jit, static_argnames=("pad_width",))
def _jit_pad_nd_device(
    arr: jax.Array,
    fill_scalar: jax.Array,
    *,
    pad_width: tuple[tuple[int, int], ...],
) -> jax.Array:
    """Pad ``arr`` on its resident device using a constant scalar of matching dtype."""
    return jnp.pad(arr, pad_width, mode="constant", constant_values=fill_scalar)


def _pad_nd_jax(
    arr: jax.Array,
    target_shape: tuple[int, ...],
    *,
    fill_value: float | int | bool,
    device: jax.Device | None = None,
    use_device_pad: bool | None = None,
) -> jax.Array:
    """Pad a JAX array along each axis up to ``target_shape`` on ``device`` (host CPU by default).

    When ``device`` is a non-CPU accelerator (e.g. GPU), uploads only the compact unpadded
    array to ``device`` and runs the hoisted :func:`_jit_pad_nd_device` kernel on-device so
    host RAM never allocates a full padded temporary and PCIe traffic stays proportional to
    the unpadded map size.
    """
    target_dev = jax.devices("cpu")[0] if device is None else device
    cur = tuple(int(d) for d in arr.shape)
    if cur == target_shape:
        return jax.device_put(arr, target_dev)
    pad_width = tuple((0, t - c) for c, t in zip(cur, target_shape, strict=True))
    pad_on_device = (target_dev.platform != "cpu") if use_device_pad is None else use_device_pad
    if pad_on_device:
        arr_dev = jax.device_put(arr, target_dev)
        fill_dev = jax.device_put(np.asarray(fill_value, dtype=arr.dtype), target_dev)
        out = _jit_pad_nd_device(arr_dev, fill_dev, pad_width=pad_width)
        del arr_dev, fill_dev
        return out
    padded = np.pad(np.asarray(arr), pad_width, mode="constant", constant_values=fill_value).astype(
        arr.dtype, copy=False
    )
    out = jax.device_put(padded, target_dev)
    del padded
    return out


def _pad_sight_bvh_single(
    bvh: SightBVH,
    bvh_shape: tuple[int, int, int],
    *,
    device: jax.Device | None = None,
) -> SightBVH:
    """Pad one ``SightBVH`` to ``(max_nodes, max_leaves, leaf_size)`` with inert ``-1`` escapes."""
    max_nodes, max_leaves, leaf_size = bvh_shape
    target_dev = jax.devices("cpu")[0] if device is None else device
    return SightBVH(
        origin=jax.device_put(bvh.origin, target_dev),
        bmin=_pad_nd_jax(bvh.bmin, (max_nodes, 3), fill_value=0.0, device=target_dev),
        bmax=_pad_nd_jax(bvh.bmax, (max_nodes, 3), fill_value=0.0, device=target_dev),
        miss_next=_pad_nd_jax(bvh.miss_next, (max_nodes,), fill_value=NO_INDEX, device=target_dev),
        leaf_idx=_pad_nd_jax(bvh.leaf_idx, (max_nodes,), fill_value=NO_INDEX, device=target_dev),
        leaf_v0=_pad_nd_jax(bvh.leaf_v0, (max_leaves, leaf_size, 3), fill_value=0.0, device=target_dev),
        leaf_e1=_pad_nd_jax(bvh.leaf_e1, (max_leaves, leaf_size, 3), fill_value=0.0, device=target_dev),
        leaf_e2=_pad_nd_jax(bvh.leaf_e2, (max_leaves, leaf_size, 3), fill_value=0.0, device=target_dev),
    )


def compute_common_map_pad_target(
    map_specs: Sequence[MapSpec],
    *,
    unify_rules: bool = False,
) -> CommonMapPadTarget:
    """Compute common padded target shapes across ``map_specs`` without allocating padded arrays."""
    specs = list(map_specs)
    if not specs:
        raise ValueError("map_specs must be non-empty")

    max_caps = BucketCaps(
        areas=max(s.config.caps.areas for s in specs),
        edges=max(s.config.caps.edges for s in specs),
        doors=max(s.config.caps.doors for s in specs),
        breakables=max(s.config.caps.breakables for s in specs),
        agents=max(s.config.caps.agents for s in specs),
        ordnance=max(s.config.caps.ordnance for s in specs),
        smoke=max(s.config.caps.smoke for s in specs),
        fire=max(s.config.caps.fire for s in specs),
        rays=max(s.config.caps.rays for s in specs),
        pickups=max(s.config.caps.pickups for s in specs),
    )
    tables_list = [s.tables for s in specs]
    any_packed_sight = (
        max_caps.areas >= 8
        and max_caps.areas % 8 == 0
        and any(is_packed_sight_table(t.sight_table) for t in tables_list)
    )
    min_shapes = _optional_pad_min_shapes(max_caps)
    if any_packed_sight:
        min_shapes["sight_table"] = (max_caps.areas, max_caps.areas // 8)
    optional_shapes: list[tuple[str, tuple[int, ...]]] = []
    for attr, _ in _OPTIONAL_PAD_FILL_VALUES:
        vals = [getattr(t, attr) for t in tables_list]
        if attr == "foliage_spheres":
            non_none = [v for v in vals if v is not None]
            if not non_none:
                continue
            ndims = {int(v.ndim) for v in non_none}
            if len(ndims) != 1:
                continue
            ndim = next(iter(ndims))
            target_shape = tuple(max(int(v.shape[ax]) for v in non_none) for ax in range(ndim))
            optional_shapes.append((attr, target_shape))
            continue
        if any(v is None for v in vals):
            continue
        ndims = {int(v.ndim) for v in vals}
        if len(ndims) != 1:
            continue
        ndim = next(iter(ndims))
        if attr == "sight_table" and any_packed_sight and ndim == 2:
            optional_shapes.append((attr, (max_caps.areas, max_caps.areas // 8)))
            continue
        min_shape = min_shapes.get(attr)
        target_shape = tuple(
            max([int(v.shape[ax]) for v in vals] + ([int(min_shape[ax])] if min_shape is not None else []))
            for ax in range(ndim)
        )
        optional_shapes.append((attr, target_shape))

    bvhs = [t.sight_bvh for t in tables_list]
    sight_bvh_shape: tuple[int, int, int] | None = None
    if all(b is not None for b in bvhs):
        concrete = [b for b in bvhs if b is not None]
        sight_bvh_shape = (
            max(int(b.bmin.shape[0]) for b in concrete),
            max(int(b.leaf_v0.shape[0]) for b in concrete),
            int(concrete[0].leaf_v0.shape[1]),
        )

    max_stages = max(s.rules.num_stages for s in specs)
    unified_rules = (
        replace(specs[0].rules, num_stages=max_stages, stage_is_cache=(False,) * max_stages) if unify_rules else None
    )
    any_compact_walk = any(t.walk_target_col is not None for t in tables_list)
    walk_cols: int | None = (
        max(max(int(t.walk_next.shape[-1]), int(t.walk_dist.shape[-1])) for t in tables_list)
        if any_compact_walk
        else None
    )
    return CommonMapPadTarget(
        caps=max_caps,
        optional_field_shapes=tuple(optional_shapes),
        sight_bvh_shape=sight_bvh_shape,
        unified_rules=unified_rules,
        walk_cols=walk_cols,
        sight_table_packed=any_packed_sight,
    )


def pad_sim_static_tables(
    tables: SimStaticTables,
    target: CommonMapPadTarget,
    *,
    device: jax.Device | None = None,
) -> SimStaticTables:
    """Pad a single :class:`SimStaticTables` on-the-fly to ``target`` on ``device`` (CPU by default)."""
    max_caps = target.caps
    target_walk_cols = max_caps.areas if target.walk_cols is None else int(target.walk_cols)
    updates: dict[str, Any] = {
        "area_centers": _pad_nd_jax(tables.area_centers, (max_caps.areas, 3), fill_value=0.0, device=device),
        "area_rects": _pad_nd_jax(tables.area_rects, (max_caps.areas, 4), fill_value=0.0, device=device),
        "area_heights": _pad_nd_jax(tables.area_heights, (max_caps.areas, 2), fill_value=0.0, device=device),
        "edge_src": _pad_nd_jax(tables.edge_src, (max_caps.edges,), fill_value=NO_INDEX, device=device),
        "edge_dst": _pad_nd_jax(tables.edge_dst, (max_caps.edges,), fill_value=NO_INDEX, device=device),
        "edge_flags": _pad_nd_jax(tables.edge_flags, (max_caps.edges,), fill_value=0, device=device),
        "walk_next": _pad_nd_jax(
            tables.walk_next, (max_caps.areas, target_walk_cols), fill_value=NO_INDEX, device=device
        ),
        "walk_dist": _pad_nd_jax(
            tables.walk_dist, (max_caps.areas, target_walk_cols), fill_value=float("inf"), device=device
        ),
    }
    if target.walk_cols is not None:
        if tables.walk_target_col is not None:
            updates["walk_target_col"] = _pad_nd_jax(
                tables.walk_target_col, (max_caps.areas,), fill_value=NO_INDEX, device=device
            )
        else:
            orig_cols = int(tables.walk_next.shape[-1])
            identity_col = np.full((max_caps.areas,), NO_INDEX, dtype=np.int32)
            identity_col[:orig_cols] = np.arange(orig_cols, dtype=np.int32)
            target_dev = jax.devices("cpu")[0] if device is None else device
            updates["walk_target_col"] = jax.device_put(identity_col, target_dev)
        if tables.walk_target_areas is not None:
            updates["walk_target_areas"] = _pad_nd_jax(
                tables.walk_target_areas, (target_walk_cols,), fill_value=NO_INDEX, device=device
            )
        else:
            orig_cols = int(tables.walk_next.shape[-1])
            identity_areas = np.full((target_walk_cols,), NO_INDEX, dtype=np.int32)
            identity_areas[:orig_cols] = np.arange(orig_cols, dtype=np.int32)
            target_dev = jax.devices("cpu")[0] if device is None else device
            updates["walk_target_areas"] = jax.device_put(identity_areas, target_dev)
    for attr, target_shape in target.optional_field_shapes:
        val = getattr(tables, attr)
        if val is not None:
            if attr == "sight_table" and target.sight_table_packed and not is_packed_sight_table(val):
                packed_np = np.packbits(np.asarray(val, dtype=np.bool_), axis=-1)
                val = jnp.asarray(packed_np, dtype=jnp.uint8)
            fill_val: float | int | bool = (
                0 if (attr == "sight_table" and target.sight_table_packed) else _OPTIONAL_PAD_FILL_MAP[attr]
            )
            updates[attr] = _pad_nd_jax(val, target_shape, fill_value=fill_val, device=device)
        elif attr == "foliage_spheres":
            target_dev = jax.devices("cpu")[0] if device is None else device
            updates[attr] = jax.device_put(np.zeros(target_shape, dtype=np.float32), target_dev)
    if target.sight_bvh_shape is not None and tables.sight_bvh is not None:
        updates["sight_bvh"] = _pad_sight_bvh_single(tables.sight_bvh, target.sight_bvh_shape, device=device)
    new_tables = tables._replace(**updates)
    if device is not None:
        new_tables = jax.device_put(new_tables, device)
    return new_tables


def pad_single_map_spec(
    spec: MapSpec,
    target: CommonMapPadTarget,
    *,
    device: jax.Device | None = None,
) -> MapSpec:
    """Pad one :class:`MapSpec` to ``target`` while preserving its unpadded ``source_digest``."""
    from mapgen.sim.core.train_runner_config import _compute_single_map_digest  # noqa: PLC0415

    orig_digest = spec.source_digest or _compute_single_map_digest(spec)
    new_tables = pad_sim_static_tables(spec.tables, target, device=device)
    new_cfg = replace(spec.config, caps=target.caps)
    if target.unified_rules is None:
        new_rules = spec.rules
    else:
        can_unify_cache = spec.tables.objective_zones is not None and int(spec.tables.objective_zones.shape[-1]) >= 5
        new_rules = replace(
            spec.rules,
            num_stages=target.unified_rules.num_stages,
            stage_is_cache=target.unified_rules.stage_is_cache if can_unify_cache else spec.rules.stage_is_cache,
        )
    return spec._replace(tables=new_tables, config=new_cfg, rules=new_rules, source_digest=orig_digest)


def _tables_on_device(tables: SimStaticTables, target_dev: jax.Device) -> bool:
    """Return True when every array leaf in ``tables`` is a committed ``jax.Array`` on ``target_dev``."""
    leaves = jax.tree_util.tree_leaves(tables)
    return bool(leaves) and all(
        isinstance(leaf, jax.Array) and leaf.committed and leaf.devices() == {target_dev} for leaf in leaves
    )


def _spec_matches_pad_target(spec: MapSpec, pad_target: CommonMapPadTarget) -> bool:
    """Return True when ``spec`` already satisfies ``pad_target`` caps, table shapes, BVH, and rules."""
    t = spec.tables
    c = pad_target.caps
    walk_cols = c.areas if pad_target.walk_cols is None else int(pad_target.walk_cols)
    walk_meta_ok = (
        (t.walk_target_col is None and t.walk_target_areas is None)
        if pad_target.walk_cols is None
        else (
            t.walk_target_col is not None
            and tuple(t.walk_target_col.shape) == (c.areas,)
            and t.walk_target_areas is not None
            and tuple(t.walk_target_areas.shape) == (walk_cols,)
        )
    )
    required_ok = (
        spec.config.caps == c
        and tuple(t.area_centers.shape) == (c.areas, 3)
        and tuple(t.area_rects.shape) == (c.areas, 4)
        and tuple(t.area_heights.shape) == (c.areas, 2)
        and tuple(t.edge_src.shape) == (c.edges,)
        and tuple(t.edge_dst.shape) == (c.edges,)
        and tuple(t.edge_flags.shape) == (c.edges,)
        and tuple(t.walk_next.shape) == (c.areas, walk_cols)
        and tuple(t.walk_dist.shape) == (c.areas, walk_cols)
        and walk_meta_ok
    )
    if not required_ok:
        return False
    for attr, target_shape in pad_target.optional_field_shapes:
        val = getattr(t, attr)
        if (val is None and attr == "foliage_spheres") or (val is not None and tuple(val.shape) != target_shape):
            return False
    bvh = t.sight_bvh
    if (
        pad_target.sight_bvh_shape is not None
        and bvh is not None
        and (int(bvh.bmin.shape[0]), int(bvh.leaf_v0.shape[0]), int(bvh.leaf_v0.shape[1])) != pad_target.sight_bvh_shape
    ):
        return False
    ur = pad_target.unified_rules
    if ur is not None:
        can_unify_cache = t.objective_zones is not None and int(t.objective_zones.shape[-1]) >= 5
        if spec.rules.num_stages != ur.num_stages or (
            can_unify_cache and spec.rules.stage_is_cache != ur.stage_is_cache
        ):
            return False
    return True


def _is_map_spec_staged_for_device(
    spec: MapSpec,
    pad_target: CommonMapPadTarget | None,
    target_dev: jax.Device,
) -> bool:
    """Return True when ``spec.tables`` is already on ``target_dev`` and matches ``pad_target``."""
    return _tables_on_device(spec.tables, target_dev) and (
        pad_target is None or _spec_matches_pad_target(spec, pad_target)
    )


def stage_map_spec_for_device(
    spec: MapSpec,
    pad_target: CommonMapPadTarget | None = None,
    *,
    device: jax.Device | None = None,
) -> MapSpec:
    """Stage one :class:`MapSpec` onto ``device`` (default accelerator), lazily padding when ``pad_target`` is set.

    Returns ``spec`` unchanged (zero-copy no-op) when ``pad_target`` is set and ``spec.tables``
    is already resident on ``device`` with matching padded shapes and rules.
    """
    target_dev = jax.devices()[0] if device is None else device
    if pad_target is None:
        return spec._replace(tables=jax.device_put(spec.tables, target_dev))
    if _is_map_spec_staged_for_device(spec, pad_target, target_dev):
        return spec
    return pad_single_map_spec(spec, pad_target, device=target_dev)


def tables_on_default_device(tables: SimStaticTables) -> SimStaticTables:
    """Stage ``tables`` onto ``jax.devices()[0]`` so JITted rollouts run on the active accelerator."""
    return jax.device_put(tables, jax.devices()[0])


def pad_map_specs_to_common_shape(
    map_specs: Sequence[MapSpec],
    *,
    unify_rules: bool = False,
) -> list[MapSpec]:
    """Pad ``SimStaticTables`` and ``BucketCaps`` across maps to a common max shape.

    Allows multi-map training loops to share a single compiled XLA executable across all maps
    instead of compiling one executable per map geometry shape. Padding uses strictly inert
    sentinels (``NO_INDEX``, ``inf``, ``False``, ``NaN`` floor cells, ``-CELL`` SDF walls,
    and unreachable ``-1`` BVH nodes) so simulation outputs are bit-identical.
    """
    specs = list(map_specs)
    if len(specs) <= 1:
        return specs
    target = compute_common_map_pad_target(specs, unify_rules=unify_rules)
    return [pad_single_map_spec(spec, target) for spec in specs]


__all__ = [
    "DEFAULT_EXTRA_ROUTED_ORDER_AREAS",
    "DEFAULT_LAUNCHER_TABLE_PATH",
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
    "CommonMapPadTarget",
    "MapSpec",
    "build_launcher_tables",
    "compute_common_map_pad_target",
    "default_game_launcher_table_doc",
    "default_game_weapon_stats_doc",
    "default_game_weapon_switch_doc",
    "default_game_weapon_timings_doc",
    "extract_weapon_row",
    "load_blocked_links_sidecar",
    "map_spec_from_simmap",
    "map_spec_from_world",
    "pad_map_specs_to_common_shape",
    "pad_sim_static_tables",
    "pad_single_map_spec",
    "resolve_weapon_stats_doc",
    "stage_map_spec_for_device",
    "tables_on_default_device",
]
