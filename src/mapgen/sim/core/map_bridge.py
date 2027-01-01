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

import gc
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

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


def _pad_nd_jax(
    arr: jax.Array,
    target_shape: tuple[int, ...],
    *,
    fill_value: float | int | bool,
) -> jax.Array:
    """Pad a JAX array along each axis up to ``target_shape`` on host CPU to avoid GPU VRAM bloat."""
    cpu = jax.devices("cpu")[0]
    cur = tuple(int(d) for d in arr.shape)
    if cur == target_shape:
        return jax.device_put(arr, cpu)
    pad_width = [(0, t - c) for c, t in zip(cur, target_shape, strict=True)]
    padded = np.pad(np.asarray(arr), pad_width, mode="constant", constant_values=fill_value).astype(arr.dtype)
    return jax.device_put(padded, cpu)


def _pad_optional_table_field(
    tables_list: Sequence[SimStaticTables],
    attr: str,
    *,
    fill_value: float | int | bool,
    min_shape: tuple[int, ...] | None = None,
) -> list[jax.Array | None]:
    """Pad an optional ``SimStaticTables`` array field across maps to its common max shape."""
    vals = [getattr(t, attr) for t in tables_list]
    if any(v is None for v in vals):
        return vals
    ndims = {int(v.ndim) for v in vals}
    if len(ndims) != 1:
        return vals
    ndim = next(iter(ndims))
    target = tuple(
        max([int(v.shape[ax]) for v in vals] + ([int(min_shape[ax])] if min_shape is not None else []))
        for ax in range(ndim)
    )
    return [_pad_nd_jax(v, target, fill_value=fill_value) for v in vals]


def _pad_sight_bvh_list(tables_list: Sequence[SimStaticTables]) -> list[SightBVH | None]:
    """Pad ``SightBVH`` node and leaf arrays across maps with inert ``-1`` escape pointers."""
    bvhs: list[SightBVH | None] = [t.sight_bvh for t in tables_list]
    if any(b is None for b in bvhs):
        return bvhs
    concrete = [b for b in bvhs if b is not None]
    max_nodes = max(int(b.bmin.shape[0]) for b in concrete)
    max_leaves = max(int(b.leaf_v0.shape[0]) for b in concrete)
    leaf_size = int(concrete[0].leaf_v0.shape[1])
    out: list[SightBVH | None] = []
    for b in concrete:
        out.append(
            SightBVH(
                origin=b.origin,
                bmin=_pad_nd_jax(b.bmin, (max_nodes, 3), fill_value=0.0),
                bmax=_pad_nd_jax(b.bmax, (max_nodes, 3), fill_value=0.0),
                miss_next=_pad_nd_jax(b.miss_next, (max_nodes,), fill_value=NO_INDEX),
                leaf_idx=_pad_nd_jax(b.leaf_idx, (max_nodes,), fill_value=NO_INDEX),
                leaf_v0=_pad_nd_jax(b.leaf_v0, (max_leaves, leaf_size, 3), fill_value=0.0),
                leaf_e1=_pad_nd_jax(b.leaf_e1, (max_leaves, leaf_size, 3), fill_value=0.0),
                leaf_e2=_pad_nd_jax(b.leaf_e2, (max_leaves, leaf_size, 3), fill_value=0.0),
            )
        )
    return out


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

    from mapgen.sim.core.train_runner_config import _compute_single_map_digest  # noqa: PLC0415

    orig_digests = [s.source_digest or _compute_single_map_digest(s) for s in specs]

    tables_list = [s.tables for s in specs]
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

    hull_grids = _pad_optional_table_field(tables_list, "hull_grid", fill_value=float("nan"))
    hull_frees = _pad_optional_table_field(tables_list, "hull_free", fill_value=float("nan"))
    sdf_stands = _pad_optional_table_field(tables_list, "hull_sdf_stand", fill_value=-float(CELL))
    sdf_crouches = _pad_optional_table_field(tables_list, "hull_sdf_crouch", fill_value=-float(CELL))
    sight_grids = _pad_optional_table_field(tables_list, "sight_grid", fill_value=False)
    sight_tables = _pad_optional_table_field(
        tables_list, "sight_table", fill_value=False, min_shape=(max_caps.areas, max_caps.areas)
    )
    obj_zones = _pad_optional_table_field(tables_list, "objective_zones", fill_value=0.0)
    spawn_zones = _pad_optional_table_field(tables_list, "spawn_zones", fill_value=0.0)
    resupply_zones = _pad_optional_table_field(tables_list, "resupply_zones", fill_value=0.0)
    door_bounds = _pad_optional_table_field(tables_list, "door_bounds", fill_value=0.0, min_shape=(max_caps.doors, 6))
    door_valid = _pad_optional_table_field(tables_list, "door_valid", fill_value=False, min_shape=(max_caps.doors,))
    door_openable = _pad_optional_table_field(
        tables_list, "door_player_openable", fill_value=False, min_shape=(max_caps.doors,)
    )
    brk_bounds = _pad_optional_table_field(
        tables_list, "breakable_bounds", fill_value=0.0, min_shape=(max_caps.breakables, 6)
    )
    brk_kind = _pad_optional_table_field(tables_list, "breakable_kind", fill_value=0, min_shape=(max_caps.breakables,))
    brk_valid = _pad_optional_table_field(
        tables_list, "breakable_valid", fill_value=False, min_shape=(max_caps.breakables,)
    )
    bvhs = _pad_sight_bvh_list(tables_list)
    spawn_points = _pad_optional_table_field(tables_list, "spawn_points", fill_value=0.0)
    obj_area_idx = _pad_optional_table_field(tables_list, "objective_area_idx", fill_value=NO_INDEX)
    obj_area_mask = _pad_optional_table_field(
        tables_list, "objective_area_mask", fill_value=False, min_shape=(1, max_caps.areas)
    )
    area_lights = _pad_optional_table_field(
        tables_list, "area_light", fill_value=float(DEFAULT_FULL_LIGHT), min_shape=(max_caps.areas,)
    )
    hull_ray_packed_list = _pad_optional_table_field(tables_list, "hull_ray_packed", fill_value=HULL_RAY_PACKED_NAN)
    area_grid_list = _pad_optional_table_field(tables_list, "area_grid", fill_value=NO_INDEX)
    area_grid_meta_list = _pad_optional_table_field(tables_list, "area_grid_meta", fill_value=0.0)

    max_stages = max(s.rules.num_stages for s in specs)
    unified_rules = (
        replace(specs[0].rules, num_stages=max_stages, stage_is_cache=(False,) * max_stages) if unify_rules else None
    )

    padded: list[MapSpec] = []
    for i, spec in enumerate(specs):
        t = spec.tables
        new_tables = t._replace(
            area_centers=_pad_nd_jax(t.area_centers, (max_caps.areas, 3), fill_value=0.0),
            area_rects=_pad_nd_jax(t.area_rects, (max_caps.areas, 4), fill_value=0.0),
            area_heights=_pad_nd_jax(t.area_heights, (max_caps.areas, 2), fill_value=0.0),
            edge_src=_pad_nd_jax(t.edge_src, (max_caps.edges,), fill_value=NO_INDEX),
            edge_dst=_pad_nd_jax(t.edge_dst, (max_caps.edges,), fill_value=NO_INDEX),
            edge_flags=_pad_nd_jax(t.edge_flags, (max_caps.edges,), fill_value=0),
            walk_next=_pad_nd_jax(t.walk_next, (max_caps.areas, max_caps.areas), fill_value=NO_INDEX),
            walk_dist=_pad_nd_jax(t.walk_dist, (max_caps.areas, max_caps.areas), fill_value=float("inf")),
            hull_grid=hull_grids[i],
            hull_free=hull_frees[i],
            hull_sdf_stand=sdf_stands[i],
            hull_sdf_crouch=sdf_crouches[i],
            sight_grid=sight_grids[i],
            sight_table=sight_tables[i],
            objective_zones=obj_zones[i],
            spawn_zones=spawn_zones[i],
            resupply_zones=resupply_zones[i],
            door_bounds=door_bounds[i],
            door_valid=door_valid[i],
            door_player_openable=door_openable[i],
            breakable_bounds=brk_bounds[i],
            breakable_kind=brk_kind[i],
            breakable_valid=brk_valid[i],
            sight_bvh=bvhs[i],
            spawn_points=spawn_points[i],
            objective_area_idx=obj_area_idx[i],
            objective_area_mask=obj_area_mask[i],
            area_light=area_lights[i],
            hull_ray_packed=hull_ray_packed_list[i],
            area_grid=area_grid_list[i],
            area_grid_meta=area_grid_meta_list[i],
        )
        new_cfg = replace(spec.config, caps=max_caps)
        new_rules = spec.rules if unified_rules is None else unified_rules
        padded.append(spec._replace(tables=new_tables, config=new_cfg, rules=new_rules, source_digest=orig_digests[i]))
    return padded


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
    "MapSpec",
    "build_launcher_tables",
    "default_game_launcher_table_doc",
    "default_game_weapon_stats_doc",
    "default_game_weapon_switch_doc",
    "default_game_weapon_timings_doc",
    "extract_weapon_row",
    "load_blocked_links_sidecar",
    "map_spec_from_simmap",
    "map_spec_from_world",
    "pad_map_specs_to_common_shape",
    "resolve_weapon_stats_doc",
]
