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
from collections.abc import Iterable, Mapping, Sequence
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
    _compute_walk_matrices,  # noqa: F401
    _compute_walk_matrices_jax,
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
    pad_to_cap,
)
from mapgen.sim.core.step_obs import WEAPON_OBS_COLUMNS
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
                resolved_caps.edges,
            )
    sight_table_j = jnp.asarray(_build_sight_table(sim_map, num_areas, resolved_caps.areas), dtype=jnp.bool_)
    area_light_j = jnp.asarray(_build_area_light(sim_map, num_areas, resolved_caps.areas), dtype=jnp.float32)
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
    hull_ray_packed_np = pack_hull_ray_grid(floor_grid, free_grid)
    hull_ray_packed_j = None if hull_ray_packed_np is None else jnp.asarray(hull_ray_packed_np, dtype=jnp.int32)
    area_grid_np, area_grid_meta_np = build_area_spatial_grid(centers_pad, num_areas)
    area_grid_j, area_grid_meta_j = (
        jnp.asarray(area_grid_np, dtype=jnp.int32),
        jnp.asarray(area_grid_meta_np, dtype=jnp.float32),
    )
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
    )
    walk_next_j, walk_dist_j = _compute_walk_matrices_jax(
        num_areas,
        edge_src_raw,
        edge_dst_raw,
        edge_dist_raw,
        resolved_caps.areas,
        max_all_pairs_areas=max_all_pairs_areas,
        target_indices=all_target_indices if num_areas > max_all_pairs_areas else None,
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
        objective_area_idx=jnp.asarray(objective_area_idx, dtype=jnp.int32),
        objective_area_mask=jnp.asarray(objective_area_mask, dtype=jnp.bool_),
        area_light=area_light_j,
        hull_ray_packed=hull_ray_packed_j,
        area_grid=area_grid_j,
        area_grid_meta=area_grid_meta_j,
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


@dataclass(frozen=True, slots=True)
class CommonMapPadTarget:
    """Common target shapes and optional unified rules for lazy on-demand map padding."""

    caps: BucketCaps
    optional_field_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    sight_bvh_shape: tuple[int, int, int] | None = None
    unified_rules: ObjectiveRules | None = None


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
    min_shapes = _optional_pad_min_shapes(max_caps)
    optional_shapes: list[tuple[str, tuple[int, ...]]] = []
    for attr, _ in _OPTIONAL_PAD_FILL_VALUES:
        vals = [getattr(t, attr) for t in tables_list]
        if any(v is None for v in vals):
            continue
        ndims = {int(v.ndim) for v in vals}
        if len(ndims) != 1:
            continue
        ndim = next(iter(ndims))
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
    return CommonMapPadTarget(
        caps=max_caps,
        optional_field_shapes=tuple(optional_shapes),
        sight_bvh_shape=sight_bvh_shape,
        unified_rules=unified_rules,
    )


def pad_sim_static_tables(
    tables: SimStaticTables,
    target: CommonMapPadTarget,
    *,
    device: jax.Device | None = None,
) -> SimStaticTables:
    """Pad a single :class:`SimStaticTables` on-the-fly to ``target`` on ``device`` (CPU by default)."""
    max_caps = target.caps
    updates: dict[str, Any] = {
        "area_centers": _pad_nd_jax(tables.area_centers, (max_caps.areas, 3), fill_value=0.0, device=device),
        "area_rects": _pad_nd_jax(tables.area_rects, (max_caps.areas, 4), fill_value=0.0, device=device),
        "area_heights": _pad_nd_jax(tables.area_heights, (max_caps.areas, 2), fill_value=0.0, device=device),
        "edge_src": _pad_nd_jax(tables.edge_src, (max_caps.edges,), fill_value=NO_INDEX, device=device),
        "edge_dst": _pad_nd_jax(tables.edge_dst, (max_caps.edges,), fill_value=NO_INDEX, device=device),
        "edge_flags": _pad_nd_jax(tables.edge_flags, (max_caps.edges,), fill_value=0, device=device),
        "walk_next": _pad_nd_jax(
            tables.walk_next, (max_caps.areas, max_caps.areas), fill_value=NO_INDEX, device=device
        ),
        "walk_dist": _pad_nd_jax(
            tables.walk_dist, (max_caps.areas, max_caps.areas), fill_value=float("inf"), device=device
        ),
    }
    for attr, target_shape in target.optional_field_shapes:
        val = getattr(tables, attr)
        if val is not None:
            updates[attr] = _pad_nd_jax(val, target_shape, fill_value=_OPTIONAL_PAD_FILL_MAP[attr], device=device)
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
    new_rules = spec.rules if target.unified_rules is None else target.unified_rules
    return spec._replace(tables=new_tables, config=new_cfg, rules=new_rules, source_digest=orig_digest)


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
    "tables_on_default_device",
]
