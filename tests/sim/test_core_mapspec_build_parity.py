"""Parity and determinism tests for vectorized MapSpec build hot paths.

Covers:
- Vectorized Morton LBVH ``build_sight_bvh`` ray-hit and canonical-digest parity
  (both ``bvh_segments_blocked`` and ``bvh_raycast_first_hit_with_normal``).
- Single-read ``raw_mesh`` reuse across hull-field and sight-BVH construction in ``map_bridge``.
- Zero-copy ``memoryview`` SHA-256 digest parity in ``_compute_single_map_digest``.
- ``cKDTree``-accelerated ``build_area_spatial_grid`` bit-identical parity (including exact ties).
- Multi-threaded ``bake_clearance_sdf`` bit-identical parity against single-threaded SciPy EDT.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from scipy.ndimage import distance_transform_edt

import mapgen.sim.core.map_bridge as map_bridge_mod
import mapgen.sim.core.map_bridge_hull as map_bridge_hull_mod
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.core.bvh import (
    LEAF_SIZE,
    SightBVH,
    build_sight_bvh,
    bvh_raycast_first_hit_with_normal,
    bvh_segments_blocked,
)
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid
from mapgen.sim.core.sight import bake_clearance_sdf, bake_clearance_sdfs
from mapgen.sim.core.state import NO_INDEX, TEAM_SECURITY
from mapgen.sim.core.train_runner_config import _canonical_sight_bvh_arrays, _compute_single_map_digest
from mapgen.sim.map import SimArea, SimMap, build_sim_map
from mapgen.sim.regions import read_mesh, write_mesh

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
CHECKPOINT_BSP_FIXTURE = FIXTURES_DIR / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _reference_top_down_nodes(
    tri_min: npt.NDArray[np.float32],
    tri_max: npt.NDArray[np.float32],
    centroids: npt.NDArray[np.float32],
) -> tuple[
    list[npt.NDArray[np.float32]],
    list[npt.NDArray[np.float32]],
    npt.NDArray[np.int32],
    list[int],
    list[npt.NDArray[np.int32]],
]:
    """Reference top-down median-split tree builder."""
    order = np.arange(len(tri_min), dtype=np.int32)
    bmin_list: list[npt.NDArray[np.float32]] = []
    bmax_list: list[npt.NDArray[np.float32]] = []
    leaf_idx_list: list[int] = []
    leaf_tri_ids: list[npt.NDArray[np.int32]] = []
    parent_list: list[int] = []
    is_left_list: list[bool] = []
    right_child_list: list[int] = []

    stack: list[tuple[int, int, int, bool]] = [(0, len(tri_min), -1, False)]
    while stack:
        start, end, parent_idx, is_left = stack.pop()
        node_idx = len(bmin_list)
        if parent_idx >= 0 and not is_left:
            right_child_list[parent_idx] = node_idx
        sub = order[start:end]
        bmin_list.append(tri_min[sub].min(axis=0) - np.float32(1e-3))
        bmax_list.append(tri_max[sub].max(axis=0) + np.float32(1e-3))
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
            order[start:end] = sub[np.argpartition(c_sub[:, axis], mid)]
        split = start + mid
        stack.append((split, end, node_idx, False))
        stack.append((start, split, node_idx, True))

    num_nodes = len(bmin_list)
    miss_next = np.full(num_nodes, -1, dtype=np.int32)
    for idx in range(1, num_nodes):
        parent = parent_list[idx]
        miss_next[idx] = right_child_list[parent] if is_left_list[idx] else miss_next[parent]
    return bmin_list, bmax_list, miss_next, leaf_idx_list, leaf_tri_ids


def _reference_top_down_bvh(vertices: npt.ArrayLike, faces: npt.ArrayLike) -> SightBVH:
    """Reference top-down median-split stackless BVH builder used as a parity oracle."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris_idx = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(tris_idx) == 0:
        return build_sight_bvh(verts, tris_idx)

    tri_world = verts[tris_idx]
    origin_f32 = (0.5 * (tri_world.min(axis=(0, 1)) + tri_world.max(axis=(0, 1)))).astype(np.float32)
    tri_local = (tri_world - origin_f32.astype(np.float64)[None, None, :]).astype(np.float32)
    bmin_list, bmax_list, miss_next, leaf_idx_list, leaf_tri_ids = _reference_top_down_nodes(
        tri_local.min(axis=1), tri_local.max(axis=1), tri_local.mean(axis=1)
    )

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
        bmin=jnp.asarray(bmin_list, dtype=jnp.float32),
        bmax=jnp.asarray(bmax_list, dtype=jnp.float32),
        miss_next=jnp.asarray(miss_next, dtype=jnp.int32),
        leaf_idx=jnp.asarray(leaf_idx_list, dtype=jnp.int32),
        leaf_v0=jnp.asarray(leaf_v0, dtype=jnp.float32),
        leaf_e1=jnp.asarray(leaf_e1, dtype=jnp.float32),
        leaf_e2=jnp.asarray(leaf_e2, dtype=jnp.float32),
    )


def _reference_brute_force_area_grid(
    area_centers: npt.NDArray[np.float32],
    num_areas: int,
    *,
    grid_size: int,
    k_nearest: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Exact float32 brute-force reference for ``build_area_spatial_grid``."""
    grid = np.full((grid_size, grid_size, k_nearest), NO_INDEX, dtype=np.int32)
    meta = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    if num_areas <= 0:
        return grid, meta
    xy = np.asarray(area_centers[:num_areas, :2], dtype=np.float32)
    min_x, max_x = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
    min_y, max_y = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    extent = max(max_x - min_x, max_y - min_y, 1.0)
    cell_size = max(extent / float(grid_size), 1.0)
    meta = np.asarray([min_x, min_y, 1.0 / cell_size], dtype=np.float32)
    if num_areas <= k_nearest:
        grid[:, :, :num_areas] = np.arange(num_areas, dtype=np.int32)[None, None, :]
        return grid, meta
    coords_x = min_x + (np.arange(grid_size, dtype=np.float32) + np.float32(0.5)) * np.float32(cell_size)
    coords_y = min_y + (np.arange(grid_size, dtype=np.float32) + np.float32(0.5)) * np.float32(cell_size)
    ids = np.broadcast_to(np.arange(num_areas, dtype=np.int32)[None, :], (grid_size, num_areas))
    for ix in range(grid_size):
        dx = coords_x[ix] - xy[:, 0]
        dy = coords_y[:, None] - xy[None, :, 1]
        d2 = (dx * dx)[None, :] + dy * dy
        order = np.lexsort((ids, d2), axis=-1)
        grid[ix] = order[:, :k_nearest].astype(np.int32)
    return grid, meta


@pytest.mark.parametrize("num_tris", [1, 3, 4, 5, 17, 250])
def test_lbvh_matches_reference_ray_hits_and_canonical_digest(num_tris: int) -> None:
    rng = np.random.default_rng(100 + num_tris)
    v0 = rng.uniform(-300.0, 300.0, size=(num_tris, 3))
    v1 = v0 + rng.uniform(-45.0, 45.0, size=(num_tris, 3))
    v2 = v0 + rng.uniform(-45.0, 45.0, size=(num_tris, 3))
    verts = np.concatenate([v0, v1, v2], axis=0)
    faces = np.stack([np.arange(num_tris), np.arange(num_tris, 2 * num_tris), np.arange(2 * num_tris, 3 * num_tris)], 1)

    bvh_new = build_sight_bvh(verts, faces)
    bvh_ref = _reference_top_down_bvh(verts, faces)

    # Canonical triangle set and origin must be bit-identical.
    orig_new, tris_new = _canonical_sight_bvh_arrays(bvh_new)
    orig_ref, tris_ref = _canonical_sight_bvh_arrays(bvh_ref)
    np.testing.assert_array_equal(orig_new, orig_ref)
    np.testing.assert_array_equal(tris_new, tris_ref)

    # Exact parity for both bvh_segments_blocked and bvh_raycast_first_hit_with_normal.
    num_rays = 200
    p0 = jnp.asarray(rng.uniform(-350.0, 350.0, size=(num_rays, 3)), dtype=jnp.float32)
    p1 = jnp.asarray(rng.uniform(-350.0, 350.0, size=(num_rays, 3)), dtype=jnp.float32)
    blk_new = bvh_segments_blocked(bvh_new, p0, p1, use_pallas=False)
    blk_ref = bvh_segments_blocked(bvh_ref, p0, p1, use_pallas=False)
    np.testing.assert_array_equal(np.asarray(blk_new), np.asarray(blk_ref))

    dirs = p1 - p0
    max_dists = jnp.linalg.norm(dirs, axis=-1)
    hit_new, dist_new, norm_new = bvh_raycast_first_hit_with_normal(bvh_new, p0, dirs, max_dists, use_pallas=False)
    hit_ref, dist_ref, norm_ref = bvh_raycast_first_hit_with_normal(bvh_ref, p0, dirs, max_dists, use_pallas=False)
    np.testing.assert_array_equal(np.asarray(hit_new), np.asarray(hit_ref))
    np.testing.assert_allclose(np.asarray(dist_new), np.asarray(dist_ref), rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(norm_new), np.asarray(norm_ref), rtol=0.0, atol=1e-5)


def test_lbvh_coincident_centroids_degenerate_mesh_parity() -> None:
    rng = np.random.default_rng(77)
    num_tris = 40
    d1 = rng.uniform(5.0, 40.0, size=(num_tris, 3))
    d2 = rng.uniform(-40.0, -5.0, size=(num_tris, 3))
    # Every triangle shares the exact same centroid (0, 0, 0) -> identical 30-bit Morton codes.
    v0 = -(d1 + d2) / 3.0
    v1 = v0 + d1
    v2 = v0 + d2
    verts = np.concatenate([v0, v1, v2], axis=0)
    faces = np.stack([np.arange(num_tris), np.arange(num_tris, 2 * num_tris), np.arange(2 * num_tris, 3 * num_tris)], 1)

    bvh_new = build_sight_bvh(verts, faces)
    bvh_ref = _reference_top_down_bvh(verts, faces)

    orig_new, tris_new = _canonical_sight_bvh_arrays(bvh_new)
    orig_ref, tris_ref = _canonical_sight_bvh_arrays(bvh_ref)
    np.testing.assert_array_equal(orig_new, orig_ref)
    np.testing.assert_array_equal(tris_new, tris_ref)

    p0 = jnp.asarray(rng.uniform(-60.0, 60.0, size=(128, 3)), dtype=jnp.float32)
    p1 = jnp.asarray(rng.uniform(-60.0, 60.0, size=(128, 3)), dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(bvh_segments_blocked(bvh_new, p0, p1, use_pallas=False)),
        np.asarray(bvh_segments_blocked(bvh_ref, p0, p1, use_pallas=False)),
    )


def test_lbvh_real_fixture_bsp_parity() -> None:
    if not CHECKPOINT_BSP_FIXTURE.is_file():
        pytest.skip("fixture_checkpoint.bsp not present")
    sim_map = build_sim_map(CHECKPOINT_BSP_FIXTURE)
    mesh = sim_map.collision_mesh()
    keep = (~mesh.clip_faces) & (~mesh.see_through_faces) & (~mesh.pane_faces)
    faces = mesh.faces[keep]

    bvh_new = build_sight_bvh(mesh.vertices, faces)
    bvh_ref = _reference_top_down_bvh(mesh.vertices, faces)

    orig_new, tris_new = _canonical_sight_bvh_arrays(bvh_new)
    orig_ref, tris_ref = _canonical_sight_bvh_arrays(bvh_ref)
    np.testing.assert_array_equal(orig_new, orig_ref)
    np.testing.assert_array_equal(tris_new, tris_ref)

    rng = np.random.default_rng(2025)
    lo = mesh.vertices.min(axis=0)
    hi = mesh.vertices.max(axis=0)
    p0 = jnp.asarray(rng.uniform(lo, hi, size=(256, 3)), dtype=jnp.float32)
    p1 = jnp.asarray(rng.uniform(lo, hi, size=(256, 3)), dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(bvh_segments_blocked(bvh_new, p0, p1, use_pallas=False)),
        np.asarray(bvh_segments_blocked(bvh_ref, p0, p1, use_pallas=False)),
    )
    dirs = p1 - p0
    max_dists = jnp.linalg.norm(dirs, axis=-1)
    hit_new, dist_new, _ = bvh_raycast_first_hit_with_normal(bvh_new, p0, dirs, max_dists, use_pallas=False)
    hit_ref, dist_ref, _ = bvh_raycast_first_hit_with_normal(bvh_ref, p0, dirs, max_dists, use_pallas=False)
    np.testing.assert_array_equal(np.asarray(hit_new), np.asarray(hit_ref))
    np.testing.assert_allclose(np.asarray(dist_new), np.asarray(dist_ref), rtol=0.0, atol=1e-4)


def test_build_area_spatial_grid_bit_identical_parity() -> None:
    rng = np.random.default_rng(314)
    # 1. Random cloud larger than k_nearest.
    centers_rand = rng.uniform(-2500.0, 2500.0, size=(500, 3)).astype(np.float32)
    g_new, m_new = build_area_spatial_grid(centers_rand, 500, grid_size=24, k_nearest=16)
    g_ref, m_ref = _reference_brute_force_area_grid(centers_rand, 500, grid_size=24, k_nearest=16)
    np.testing.assert_array_equal(g_new, g_ref)
    np.testing.assert_array_equal(m_new, m_ref)

    # 2. Regular lattice with exact distance ties at the k-th boundary.
    xs, ys = np.meshgrid(np.arange(10, dtype=np.float32) * 100.0, np.arange(10, dtype=np.float32) * 100.0)
    centers_lat = np.stack([xs.ravel(), ys.ravel(), np.zeros(100, dtype=np.float32)], axis=-1)
    g_new_l, m_new_l = build_area_spatial_grid(centers_lat, 100, grid_size=16, k_nearest=8)
    g_ref_l, m_ref_l = _reference_brute_force_area_grid(centers_lat, 100, grid_size=16, k_nearest=8)
    np.testing.assert_array_equal(g_new_l, g_ref_l)
    np.testing.assert_array_equal(m_new_l, m_ref_l)

    # 3. Coincident points (all identical XY).
    centers_dup = np.zeros((40, 3), dtype=np.float32)
    g_new_d, m_new_d = build_area_spatial_grid(centers_dup, 40, grid_size=8, k_nearest=12)
    g_ref_d, m_ref_d = _reference_brute_force_area_grid(centers_dup, 40, grid_size=8, k_nearest=12)
    np.testing.assert_array_equal(g_new_d, g_ref_d)
    np.testing.assert_array_equal(m_new_d, m_ref_d)


def test_bake_clearance_sdf_threaded_bit_identical() -> None:
    rng = np.random.default_rng(99)
    # 256x256 exceeds the 16,384-cell threshold so both EDT calls run concurrently in 2 threads.
    walk_2d = rng.random((256, 256)) > 0.25
    cs = 16.0
    got_2d = bake_clearance_sdf(walk_2d, cell_size=cs)

    ref_open = np.asarray(distance_transform_edt(walk_2d, sampling=(cs, cs)), dtype=np.float64)
    ref_solid = np.asarray(distance_transform_edt(~walk_2d, sampling=(cs, cs)), dtype=np.float64)
    ref_2d = np.where(walk_2d, ref_open - 0.5 * cs, -(ref_solid - 0.5 * cs)).astype(np.float32)
    np.testing.assert_array_equal(got_2d, ref_2d)

    # 3D multi-layer grid.
    walk_3d = rng.random((3, 140, 140)) > 0.3
    got_3d = bake_clearance_sdf(walk_3d, cell_size=cs)
    ref_3d = np.stack(
        [
            np.where(
                walk_3d[layer],
                np.asarray(distance_transform_edt(walk_3d[layer], sampling=(cs, cs)), dtype=np.float64) - 0.5 * cs,
                -(np.asarray(distance_transform_edt(~walk_3d[layer], sampling=(cs, cs)), dtype=np.float64) - 0.5 * cs),
            ).astype(np.float32)
            for layer in range(3)
        ],
        axis=0,
    )
    np.testing.assert_array_equal(got_3d, ref_3d)


def test_bake_clearance_sdfs_four_way_parallel_bit_identical() -> None:
    rng = np.random.default_rng(101)
    walk_stand = rng.random((256, 256)) > 0.30
    walk_crouch = walk_stand | (rng.random((256, 256)) > 0.85)
    cs = 16.0

    # 2 large 2D grids -> all 4 EDTs run concurrently in a single 4-worker pool.
    got_stand, got_crouch = bake_clearance_sdfs((walk_stand, walk_crouch), cell_size=cs)
    ref_stand = bake_clearance_sdf(walk_stand, cell_size=cs)
    ref_crouch = bake_clearance_sdf(walk_crouch, cell_size=cs)
    np.testing.assert_array_equal(got_stand, ref_stand)
    np.testing.assert_array_equal(got_crouch, ref_crouch)

    # Mixed batch: all-open, all-solid, mixed 2D, and 3D multi-layer grid.
    all_open = np.ones((32, 32), dtype=np.bool_)
    all_solid = np.zeros((32, 32), dtype=np.bool_)
    walk_3d = rng.random((2, 160, 160)) > 0.4
    out_open, out_solid, out_2d, out_3d = bake_clearance_sdfs(
        (all_open, all_solid, walk_stand, walk_3d),
        cell_size=cs,
    )
    np.testing.assert_array_equal(out_open, bake_clearance_sdf(all_open, cell_size=cs))
    np.testing.assert_array_equal(out_solid, bake_clearance_sdf(all_solid, cell_size=cs))
    np.testing.assert_array_equal(out_2d, ref_stand)
    np.testing.assert_array_equal(out_3d, bake_clearance_sdf(walk_3d, cell_size=cs))


def test_map_bridge_reuses_raw_mesh_single_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a minimal valid room mesh (floor + wall) and write it as a real .simmesh.npz via write_mesh.
    verts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [400.0, 0.0, 0.0],
            [400.0, 200.0, 0.0],
            [0.0, 200.0, 0.0],
            [195.0, 0.0, 0.0],
            [205.0, 0.0, 0.0],
            [205.0, 200.0, 0.0],
            [195.0, 200.0, 0.0],
            [195.0, 0.0, 128.0],
            [205.0, 0.0, 128.0],
            [205.0, 200.0, 128.0],
            [195.0, 200.0, 128.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 9],
            [4, 9, 8],
            [5, 6, 10],
            [5, 10, 9],
            [6, 7, 11],
            [6, 11, 10],
            [7, 4, 8],
            [7, 8, 11],
        ],
        dtype=np.int64,
    )
    mesh = CollisionMesh(verts, faces)
    simmesh_path = tmp_path / "reuse_test.simmesh.npz"
    write_mesh(simmesh_path, mesh)

    area0 = SimArea(
        id=1,
        center=(64.0, 100.0, 0.0),
        attributes=0,
        corners=((16.0, 32.0, 0.0), (112.0, 32.0, 0.0), (112.0, 168.0, 0.0), (16.0, 168.0, 0.0)),
        place=None,
    )
    area1 = SimArea(
        id=2,
        center=(336.0, 100.0, 0.0),
        attributes=0,
        corners=((288.0, 32.0, 0.0), (384.0, 32.0, 0.0), (384.0, 168.0, 0.0), (288.0, 168.0, 0.0)),
        place=None,
    )
    vis = np.packbits(np.ones((2, 2), dtype=np.uint8), axis=1)
    sim_map = SimMap(
        map_name="reuse_test",
        nav_sha256="0" * 64,
        areas=(area0, area1),
        edges=(),
        visibility=vis,
        stages=(),
        attacking_team=TEAM_SECURITY,
        bsp_path=None,
    )

    read_calls = 0

    def counting_read_mesh(path: Path) -> CollisionMesh:
        nonlocal read_calls
        read_calls += 1
        return read_mesh(path)

    monkeypatch.setattr(map_bridge_mod, "read_mesh", counting_read_mesh)
    monkeypatch.setattr(map_bridge_hull_mod, "read_mesh", counting_read_mesh)

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=16, sim_cache=tmp_path)
    assert read_calls == 1, f"expected .simmesh.npz to be read exactly once, got {read_calls}"
    assert spec.tables.sight_bvh is not None
    assert int(spec.tables.sight_bvh.bmin.shape[0]) > 0

    origin_xy = np.asarray(spec.origin_xy, dtype=np.float32)
    p0 = jnp.asarray([[64.0 - origin_xy[0], 100.0 - origin_xy[1], 64.0]], dtype=jnp.float32)
    p1 = jnp.asarray([[336.0 - origin_xy[0], 100.0 - origin_xy[1], 64.0]], dtype=jnp.float32)
    assert bool(bvh_segments_blocked(spec.tables.sight_bvh, p0, p1, use_pallas=False)[0]) is True


def test_compute_single_map_digest_memoryview_matches_tobytes() -> None:
    area0 = SimArea(
        id=1,
        center=(64.0, 64.0, 0.0),
        attributes=0,
        corners=((0.0, 0.0, 0.0), (128.0, 0.0, 0.0), (128.0, 128.0, 0.0), (0.0, 128.0, 0.0)),
        place=None,
    )
    vis = np.packbits(np.ones((1, 1), dtype=np.uint8), axis=1)
    sim_map = SimMap(
        map_name="digest_test",
        nav_sha256="0" * 64,
        areas=(area0,),
        edges=(),
        visibility=vis,
        stages=(),
        attacking_team=TEAM_SECURITY,
        bsp_path=None,
    )
    verts = np.asarray([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64)
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    spec = map_spec_from_simmap(sim_map, collision_mesh=CollisionMesh(verts, faces), num_agents=2, num_rays=16)

    got = _compute_single_map_digest(spec)

    # Independent reference using arr.tobytes().
    hasher = hashlib.sha256()
    header = {
        "map_name": spec.map_name,
        "cell_size": float(spec.cell_size),
        "origin_xy": [float(v) for v in np.asarray(jax.device_get(spec.origin_xy), dtype=np.float32).reshape(-1)],
        "valid_area_count": int(spec.valid_area_count),
        "valid_edge_count": int(spec.valid_edge_count),
        "valid_door_count": int(spec.valid_door_count),
        "valid_breakable_count": int(spec.valid_breakable_count),
    }
    hasher.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    sight_bvh = spec.tables.sight_bvh
    tables_without_bvh = spec.tables._replace(sight_bvh=None) if sight_bvh is not None else spec.tables
    for path, leaf in jax.tree_util.tree_leaves_with_path(tables_without_bvh):
        hasher.update(jax.tree_util.keystr(path).encode("utf-8"))
        if isinstance(leaf, (jax.Array, np.ndarray)):
            arr = np.ascontiguousarray(np.asarray(jax.device_get(leaf)))
            hasher.update(f"{arr.dtype}:{arr.shape}".encode())
            hasher.update(arr.tobytes())
        else:
            hasher.update(repr(leaf).encode("utf-8"))
    assert sight_bvh is not None
    origin, tris = _canonical_sight_bvh_arrays(sight_bvh)
    hasher.update(b".sight_bvh.origin")
    hasher.update(f"{origin.dtype}:{origin.shape}".encode())
    hasher.update(origin.tobytes())
    hasher.update(b".sight_bvh.triangles")
    hasher.update(f"{tris.dtype}:{tris.shape}".encode())
    hasher.update(tris.tobytes())
    expected = hasher.hexdigest()

    assert got == expected
