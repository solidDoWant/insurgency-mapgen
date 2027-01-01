"""CPU-vs-JAX parity tests for GPU-accelerated raytracing, SightField, and stacked hull-link walking."""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import numpy.typing as npt
import pytest
import trimesh
from scipy.spatial import ConvexHull

from mapgen.cli import main as cli_main
from mapgen.geometry.collision import (
    OPENING_CELL,
    CollisionMesh,
    Openings,
    Solid,
    _cell_keys,
    _empty_rows,
    both_spans,
    crack_spans,
    load_collision_mesh,
    openings_among,
    solid_spans,
)
from mapgen.model.nav import AreaAttribute
from mapgen.sim import _hullfield_build as hfb
from mapgen.sim import borderledges, hullfield, hullroutes, jaxcache, regions, sightfield, xlaflags
from mapgen.sim.gpu_raytrace import (
    AUTO_MIN_RAYS,
    GPU_RAYTRACE_ENV,
    MIN_BVH_LEAVES,
    MIN_BVH_NODES,
    RAY_CHUNK,
    JaxRayIntersector,
    _ray_batch_size,
    gpu_raytrace_enabled,
    gpu_raytrace_mode,
)
from mapgen.sim.map import SimArea, SimEdge, SimMap, build_sim_map, visibility_matrix
from mapgen.sim.movement import RUN_SPEED


def _box_mesh(
    low: tuple[float, float, float], high: tuple[float, float, float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Outward-wound triangle mesh of an axis-aligned box."""
    x0, y0, z0 = low
    x1, y1, z1 = high
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _merge_boxes(
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
]:
    verts_list: list[npt.NDArray[np.float64]] = []
    faces_list: list[npt.NDArray[np.int64]] = []
    offset = 0
    for low, high in boxes:
        v, f = _box_mesh(low, high)
        verts_list.append(v)
        faces_list.append(f + offset)
        offset += len(v)
    return np.vstack(verts_list), np.vstack(faces_list)


def _multi_room_mesh() -> CollisionMesh:
    """Synthetic two-story multi-room building with a doorway, pillar, stairwell, and glass window."""
    solid_boxes = [
        # Ground floor slab
        ((-256.0, -256.0, -16.0), (256.0, 256.0, 0.0)),
        # Second floor slab over east half (leaving west half open as atrium / stairwell)
        ((16.0, -256.0, 128.0), (256.0, 256.0, 144.0)),
        # Outer perimeter walls
        ((-256.0, -256.0, 0.0), (-240.0, 256.0, 256.0)),
        ((240.0, -256.0, 0.0), (256.0, 256.0, 256.0)),
        ((-256.0, -256.0, 0.0), (256.0, -240.0, 256.0)),
        ((-256.0, 240.0, 0.0), (256.0, 256.0, 256.0)),
        # Partition wall at x in [0, 16] with a doorway in y in [-48, 48] and transom above z=96
        ((0.0, -240.0, 0.0), (16.0, -48.0, 128.0)),
        ((0.0, 48.0, 0.0), (16.0, 240.0, 128.0)),
        ((0.0, -48.0, 96.0), (16.0, 48.0, 128.0)),
        # Cover pillar in west room
        ((-140.0, -32.0, 0.0), (-108.0, 32.0, 88.0)),
        # Low chest-high crate in east room
        ((100.0, -40.0, 0.0), (148.0, 40.0, 44.0)),
        # Second-floor dividing wall with a window opening
        ((120.0, -240.0, 144.0), (136.0, -64.0, 256.0)),
        ((120.0, 64.0, 144.0), (136.0, 240.0, 256.0)),
        ((120.0, -64.0, 144.0), (136.0, 64.0, 180.0)),
        ((120.0, -64.0, 224.0), (136.0, 64.0, 256.0)),
        # Steps from west room up toward east room
        ((-48.0, -160.0, 0.0), (-16.0, -96.0, 12.0)),
    ]
    glass_boxes = [
        # Glass pane inside the second-floor window opening
        ((126.0, -64.0, 180.0), (130.0, 64.0, 224.0)),
    ]
    verts_s, faces_s = _merge_boxes(solid_boxes)
    verts_g, faces_g = _merge_boxes(glass_boxes)
    verts = np.vstack([verts_s, verts_g])
    faces = np.vstack([faces_s, faces_g + len(verts_s)])
    glass_mask = np.zeros(len(faces), dtype=np.bool_)
    glass_mask[len(faces_s) :] = True
    return CollisionMesh(verts, faces, glass_faces=glass_mask)


def _area(area_id: int, x: float, y: float, z: float, *, half: float = 32.0, attrs: int = 0) -> SimArea:
    corners = (
        (x - half, y - half, z),
        (x + half, y - half, z),
        (x + half, y + half, z),
        (x - half, y + half, z),
    )
    return SimArea(id=area_id, center=(x, y, z), attributes=attrs, corners=corners, place=None)


def _multi_room_sim() -> SimMap:
    areas = (
        _area(1, -192.0, -128.0, 0.0),
        _area(2, -192.0, 0.0, 0.0),
        _area(3, -192.0, 128.0, 0.0),
        _area(4, -64.0, 0.0, 0.0),
        _area(5, 64.0, 0.0, 0.0),
        _area(6, 192.0, -128.0, 0.0),
        _area(7, 192.0, 128.0, 0.0, attrs=int(AreaAttribute.CROUCH)),
        _area(8, 64.0, 0.0, 144.0),
        _area(9, 192.0, 0.0, 144.0),
        _area(10, -124.0, 0.0, 0.0),  # overlaps cover pillar center
    )
    pairs = [
        (1, 2),
        (2, 1),
        (2, 3),
        (3, 2),
        (2, 4),
        (4, 2),
        (4, 5),
        (5, 4),
        (5, 6),
        (6, 5),
        (5, 7),
        (7, 5),
        (1, 6),  # blocked by partition wall
        (3, 7),  # blocked by partition wall
        (8, 9),  # blocked by second-floor wall/glass
        (2, 10),  # pillar overlap
    ]
    by_id = {a.id: a for a in areas}
    edges = tuple(
        SimEdge(
            source=a,
            target=b,
            distance=float(np.linalg.norm(np.array(by_id[b].center) - np.array(by_id[a].center))),
            seconds=float(np.linalg.norm(np.array(by_id[b].center) - np.array(by_id[a].center))) / RUN_SPEED,
            kind="walk",
        )
        for a, b in pairs
    )
    all_ids = [a.id for a in areas]
    vis = visibility_matrix(all_ids, dict.fromkeys(all_ids, all_ids))
    return SimMap(map_name="synthetic_multiroom", attacking_team=0, areas=areas, edges=edges, visibility=vis, stages=())


@contextmanager
def _raytrace_env(monkeypatch: pytest.MonkeyPatch, value: str) -> Generator[None]:
    monkeypatch.setenv(GPU_RAYTRACE_ENV, value)
    yield


def test_gpu_raytrace_mode_and_auto_detection() -> None:
    assert gpu_raytrace_mode({}) == "auto"
    assert gpu_raytrace_mode({GPU_RAYTRACE_ENV: "auto"}) == "auto"
    for val in ("1", "true", "ON", "yes"):
        assert gpu_raytrace_mode({GPU_RAYTRACE_ENV: val}) == "on"
        assert gpu_raytrace_enabled(ray_count=1, environ={GPU_RAYTRACE_ENV: val}) is True
    for val in ("0", "false", "OFF", "no"):
        assert gpu_raytrace_mode({GPU_RAYTRACE_ENV: val}) == "off"
        assert gpu_raytrace_enabled(ray_count=100_000, environ={GPU_RAYTRACE_ENV: val}) is False
    with pytest.raises(ValueError, match=GPU_RAYTRACE_ENV):
        gpu_raytrace_mode({GPU_RAYTRACE_ENV: "maybe"})
    assert gpu_raytrace_enabled(ray_count=AUTO_MIN_RAYS, environ={"MAPGEN_SIM_DEVICE": "cpu"}) is False
    assert gpu_raytrace_enabled(ray_count=AUTO_MIN_RAYS - 1, environ={}) is False


def test_jax_bvh_visible_many_matches_cpu_embree(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _multi_room_mesh()
    rng = np.random.default_rng(42)
    starts = rng.uniform([-230.0, -230.0, 8.0], [230.0, 230.0, 240.0], size=(600, 3))
    ends = rng.uniform([-230.0, -230.0, 8.0], [230.0, 230.0, 240.0], size=(600, 3))
    # Include deterministic doorway, glass window, solid wall, and zero-length edge cases.
    special = np.array(
        [
            [[-64.0, 0.0, 64.0], [64.0, 0.0, 64.0]],  # clear through doorway
            [[-64.0, -128.0, 64.0], [64.0, -128.0, 64.0]],  # blocked by partition wall
            [[64.0, 0.0, 200.0], [192.0, 0.0, 200.0]],  # clear through glass window
            [[64.0, 0.0, 160.0], [192.0, 0.0, 160.0]],  # blocked by window sill
            [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],  # zero-length segment
        ],
        dtype=np.float64,
    )
    segments = np.concatenate([np.stack([starts, ends], axis=1), special], axis=0)

    with _raytrace_env(monkeypatch, "0"):
        cpu_vis = mesh.visible_many(segments)
    with _raytrace_env(monkeypatch, "1"):
        gpu_vis = mesh.visible_many(segments)

    np.testing.assert_array_equal(gpu_vis, cpu_vis)
    # Chunk size must not change results.
    intersector = JaxRayIntersector(mesh.vertices, mesh._sight_faces)
    chunked_vis = intersector.visible_many(segments, chunk_size=37)
    np.testing.assert_array_equal(chunked_vis, cpu_vis)
    # Verify float32-only device storage and zero x64 requirement.
    assert not jax.config.jax_enable_x64
    assert intersector.bvh.bmin.dtype == np.float32
    assert intersector.bvh.leaf_v0.dtype == np.float32


def test_jax_bvh_intersects_first_matches_embree() -> None:
    mesh = _multi_room_mesh()
    faces = mesh._sight_faces
    embree = trimesh.ray.ray_pyembree.RayMeshIntersector(
        trimesh.Trimesh(mesh.vertices, faces, process=False, validate=False)
    )
    gpu = JaxRayIntersector(mesh.vertices, faces)

    rng = np.random.default_rng(7)
    origins = rng.uniform([-220.0, -220.0, 16.0], [220.0, 220.0, 230.0], size=(256, 3))
    dirs = rng.normal(size=(256, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    cpu_hits = embree.intersects_first(origins, dirs)
    gpu_hits = gpu.intersects_first(origins, dirs, chunk_size=64)
    # Hit vs miss must match everywhere, and hit distances must agree within float32 tolerance.
    np.testing.assert_array_equal(gpu_hits >= 0, cpu_hits >= 0)
    both_hit = (cpu_hits >= 0) & (gpu_hits >= 0)
    assert both_hit.any()
    # Where faces differ (e.g. coplanar diagonal edge tie), hit planes must be at identical distance.
    mismatch = np.flatnonzero(both_hit & (cpu_hits != gpu_hits))
    for k in mismatch:
        v_cpu = mesh.vertices[faces[cpu_hits[k]]]
        v_gpu = mesh.vertices[faces[gpu_hits[k]]]
        n_cpu = np.cross(v_cpu[1] - v_cpu[0], v_cpu[2] - v_cpu[0])
        n_gpu = np.cross(v_gpu[1] - v_gpu[0], v_gpu[2] - v_gpu[0])
        t_cpu = float(np.dot(v_cpu[0] - origins[k], n_cpu) / np.dot(dirs[k], n_cpu))
        t_gpu = float(np.dot(v_gpu[0] - origins[k], n_gpu) / np.dot(dirs[k], n_gpu))
        assert abs(t_cpu - t_gpu) < 1e-2


def test_floor_below_gpu_matches_cpu_on_stair_ledge_and_shared_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build an axis-aligned stair/ledge with vertical risers and a rotated upper ledge above a lower floor,
    # at large Hammer world coordinates so float32 recentering differs from Embree's unit-box scaling.
    ox, oy = 2048.3, -1536.7
    angle = np.deg2rad(37.0)
    ca, sa = float(np.cos(angle)), float(np.sin(angle))

    def _rot(lx: float, ly: float, z: float) -> list[float]:
        return [ox + 200.0 + ca * lx - sa * ly, oy + 40.0 + sa * lx + ca * ly, z]

    verts = np.array(
        [
            # Axis-aligned upper stair top at z=64 (two coplanar tris sharing diagonal 0-2)
            [ox, oy, 64.0],
            [ox + 128.0, oy, 64.0],
            [ox + 128.0, oy + 128.0, 64.0],
            [ox, oy + 128.0, 64.0],
            # Vertical stair riser along y=oy (z=0..64)
            [ox, oy, 0.0],
            [ox + 128.0, oy, 0.0],
            # Rotated upper ledge at z=48 (two coplanar tris sharing diagonal 6-8)
            _rot(0.0, 0.0, 48.0),
            _rot(96.0, 0.0, 48.0),
            _rot(96.0, 96.0, 48.0),
            _rot(0.0, 96.0, 48.0),
            # Lower floor at z=0 (two coplanar tris sharing diagonal 10-12)
            [ox - 256.0, oy - 256.0, 0.0],
            [ox + 512.0, oy - 256.0, 0.0],
            [ox + 512.0, oy + 512.0, 0.0],
            [ox - 256.0, oy + 512.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 1],
            [4, 1, 0],
            [6, 7, 8],
            [6, 8, 9],
            [10, 11, 12],
            [10, 12, 13],
        ],
        dtype=np.int64,
    )
    mesh = CollisionMesh(verts, faces)

    # Free boundary edges & tiny outside/inside offsets on the axis-aligned stair.
    epsilons = (-1e-3, -5e-4, -1e-4, -1e-5, -1e-6, 0.0, 1e-6, 1e-5, 1e-4)
    edge_pts: list[list[float]] = []
    for eps in epsilons:
        edge_pts.append([ox + 64.0, oy + eps, 120.0])
        edge_pts.append([ox + 64.0, oy + 128.0 - eps, 120.0])
        edge_pts.append([ox + eps, oy + 64.0, 120.0])
        edge_pts.append([ox + 128.0 - eps, oy + 64.0, 120.0])
    # Exact free boundary edges and corners of the rotated upper ledge.
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        for eps in (-5e-4, -1e-5, 0.0, 1e-5):
            edge_pts.append(_rot(96.0 * t, eps, 120.0))
            edge_pts.append(_rot(96.0 * t, 96.0 - eps, 120.0))
            edge_pts.append(_rot(eps, 96.0 * t, 120.0))
    # Shared interior diagonal edges (must not leak through cracks between coplanar triangles).
    shared_pts = [
        [ox + 32.0, oy + 32.0, 120.0],
        [ox + 64.0, oy + 64.0, 120.0],
        [ox + 96.0, oy + 96.0, 120.0],
        _rot(48.0, 48.0, 120.0),
        [ox - 128.0, oy - 128.0, 120.0],
    ]
    # Clean interior points well away from all edges (must stay non-borderline on GPU).
    interior_pts = [
        [ox + 32.0, oy + 96.0, 120.0],
        [ox + 96.0, oy + 32.0, 120.0],
        _rot(24.0, 72.0, 120.0),
        [ox - 128.0, oy + 256.0, 120.0],
    ]
    pts = np.array([*edge_pts, *shared_pts, *interior_pts], dtype=np.float64)

    with _raytrace_env(monkeypatch, "0"):
        cpu_z = mesh.floor_below(pts)
    with _raytrace_env(monkeypatch, "1"):
        gpu_z = mesh.floor_below(pts)

    np.testing.assert_array_equal(np.isnan(gpu_z), np.isnan(cpu_z))
    np.testing.assert_allclose(gpu_z[~np.isnan(cpu_z)], cpu_z[~np.isnan(cpu_z)], atol=1e-5)

    # Shared interior edges must hit their floor without leaking through cracks.
    shared_slice = slice(len(edge_pts), len(edge_pts) + len(shared_pts))
    np.testing.assert_allclose(gpu_z[shared_slice], np.array([64.0, 64.0, 64.0, 48.0, 0.0]), atol=1e-5)

    # Verify XLA and Pallas-interpret agree on both face index and borderline mask, and clean interiors are not flagged.
    down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), pts.shape)
    intersector = mesh._get_ground_gpu_intersector()
    xla_faces, xla_border = intersector.intersects_first(pts, down, use_pallas=False, return_borderline=True)
    pallas_faces, pallas_border = intersector.intersects_first(
        pts, down, use_pallas=True, interpret=True, return_borderline=True
    )
    np.testing.assert_array_equal(pallas_border, xla_border)
    np.testing.assert_array_equal(pallas_faces[~xla_border], xla_faces[~xla_border])
    assert not xla_border[-len(interior_pts) :].any()


def test_snap_to_ground_gpu_matches_cpu_on_ledge_corner(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim.ground import snap_to_ground  # noqa: PLC0415

    ox, oy = 1024.5, -512.25
    verts = np.array(
        [
            [ox, oy, 64.0],
            [ox + 128.0, oy, 64.0],
            [ox + 128.0, oy + 128.0, 64.0],
            [ox, oy + 128.0, 64.0],
            [ox - 128.0, oy - 128.0, 0.0],
            [ox + 256.0, oy - 128.0, 0.0],
            [ox + 256.0, oy + 256.0, 0.0],
            [ox - 128.0, oy + 256.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    mesh = CollisionMesh(verts, faces)
    # Area with two corners 5e-4 outside the upper ledge edge over a 64-unit drop.
    area = SimArea(
        id=1,
        center=(ox + 64.0, oy + 64.0, 64.0),
        corners=(
            (ox + 16.0, oy - 5e-4, 64.0),
            (ox + 112.0, oy - 5e-4, 64.0),
            (ox + 112.0, oy + 112.0, 64.0),
            (ox + 16.0, oy + 112.0, 64.0),
        ),
        attributes=0,
        place="",
        hiding_spots=((ox + 64.0, oy - 5e-4, 64.0),),
    )
    sim = SimMap(
        map_name="ledge_test",
        attacking_team=None,
        areas=(area,),
        edges=(),
        visibility=visibility_matrix([area.id], {}),
        stages=(),
    )

    with _raytrace_env(monkeypatch, "0"):
        cpu_sim, cpu_report = snap_to_ground(sim, mesh)
    with _raytrace_env(monkeypatch, "1"):
        gpu_sim, gpu_report = snap_to_ground(sim, mesh)

    assert gpu_report == cpu_report
    assert gpu_sim.areas == cpu_sim.areas
    # Corners just outside the ledge must drop to the lower floor (z=0), matching CPU Embree.
    assert gpu_sim.areas[0].corners[0][2] == 0.0
    assert gpu_sim.areas[0].corners[1][2] == 0.0
    assert gpu_sim.areas[0].corners[2][2] == 64.0
    assert gpu_sim.areas[0].corners[3][2] == 64.0


def test_jax_bvh_empty_mesh() -> None:
    empty = JaxRayIntersector(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64))
    segs = np.array([[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]], dtype=np.float64)
    np.testing.assert_array_equal(empty.visible_many(segs), np.array([True]))
    np.testing.assert_array_equal(empty.intersects_first([[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]), np.array([-1]))


def test_ray_visibility_matrix_cpu_vs_jax_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _multi_room_mesh()
    sim = _multi_room_sim()

    with _raytrace_env(monkeypatch, "0"):
        cpu_sim = sim.with_ray_visibility(mesh)
    with _raytrace_env(monkeypatch, "1"):
        gpu_sim = sim.with_ray_visibility(mesh)

    assert cpu_sim.ray_visibility is not None
    assert gpu_sim.ray_visibility is not None
    np.testing.assert_array_equal(gpu_sim.ray_visibility, cpu_sim.ray_visibility)


def test_sight_field_build_cpu_vs_jax_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _multi_room_mesh()
    # Add an open single-quad upright panel so `_face_plates` + `intersects_first` executes.
    extra_v = np.array(
        [
            [-80.0, 80.0, 0.0],
            [-80.0, 140.0, 0.0],
            [-80.0, 140.0, 72.0],
            [-80.0, 80.0, 72.0],
        ],
        dtype=np.float64,
    )
    base_v = len(mesh.vertices)
    verts = np.vstack([mesh.vertices, extra_v])
    extra_f = np.array([[base_v, base_v + 1, base_v + 2], [base_v, base_v + 2, base_v + 3]], dtype=np.int64)
    faces = np.vstack([mesh.faces, extra_f])
    glass = np.concatenate([mesh.glass_faces, np.zeros(2, dtype=np.bool_)])
    mesh_open = CollisionMesh(verts, faces, glass_faces=glass)

    triangles = hullfield.mesh_triangles(mesh_open)
    box = np.array([-256.0, -256.0, 256.0, 256.0], dtype=np.float64)
    z_span = (-16.0, 256.0)

    sightfield._PLATES.clear()
    with _raytrace_env(monkeypatch, "0"):
        cpu_sf = sightfield.build_sight_field(triangles, box, z_span)

    sightfield._PLATES.clear()
    with _raytrace_env(monkeypatch, "1"):
        gpu_sf = sightfield.build_sight_field(triangles, box, z_span)

    np.testing.assert_array_equal(gpu_sf.origin, cpu_sf.origin)
    np.testing.assert_array_equal(gpu_sf.solid, cpu_sf.solid)
    assert (cpu_sf.glass is None) == (gpu_sf.glass is None)
    if cpu_sf.glass is not None and gpu_sf.glass is not None:
        np.testing.assert_array_equal(gpu_sf.glass, cpu_sf.glass)


def test_stacked_mover_and_arrive_jobs_match_single_link_reference() -> None:
    mesh = _multi_room_mesh()
    sim = _multi_room_sim()
    triangles = hullfield.mesh_triangles(mesh)
    areas = {a.id: a for a in sim.areas}
    links = [(areas[e.source], areas[e.target]) for e in sim.edges]

    centers = np.array([[a.center, b.center] for a, b in links], dtype=np.float64)
    fields = hullroutes._fields_about(triangles, centers, (0.0, 0.0))
    grids = [(f.floors, f.free, f.origin) for f in fields]

    # Compare mover_passes_jobs against per-grid mover_passes.
    jobs = [
        (g, np.array([a.center], dtype=np.float32), np.array([b.center], dtype=np.float32), hullroutes._EXACT_REACH)
        for g, (a, b) in zip(grids, links, strict=True)
    ]
    batched_moved = hullroutes.mover_passes_jobs(
        jobs, step=RUN_SPEED * hullroutes.MOVER_DT, least=hullroutes._LINK_ROWS
    )
    ref_moved = [
        hullroutes.mover_passes(g, s, e, step=RUN_SPEED * hullroutes.MOVER_DT, reach=r, least=hullroutes._LINK_ROWS)
        for g, s, e, r in jobs
    ]
    for got, expected in zip(batched_moved, ref_moved, strict=True):
        np.testing.assert_array_equal(got, expected)

    # Compare _arrive_jobs against per-link _arrive.
    batched_arrive = hullroutes._arrive_jobs(grids, links)
    ref_arrive = np.array([bool(hullroutes._arrive(g, [link])[0]) for g, link in zip(grids, links, strict=True)])
    np.testing.assert_array_equal(batched_arrive, ref_arrive)

    # End-to-end blocked_links and borderledges._ledges run cleanly with stacked exact walking.
    blocked = hullroutes.blocked_links(sim, mesh, exact=True)
    assert (1, 6) in blocked
    assert (3, 7) in blocked
    assert (4, 5) not in blocked
    ledges = borderledges._ledges(sim, mesh)
    assert isinstance(ledges, frozenset)


def test_solid_faces_gpu_bvh_and_aabb_culling_match_cpu_embree(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _multi_room_mesh()
    rng = np.random.default_rng(77)
    # Mix of interior points, exterior points inside AABB, and points strictly above the mesh AABB.
    inside_aabb = rng.uniform(low=[-300.0, -300.0, -32.0], high=[300.0, 300.0, 200.0], size=(600, 3))
    above_aabb = rng.uniform(low=[-300.0, -300.0, 300.0], high=[300.0, 300.0, 500.0], size=(100, 3))
    pts = np.vstack([inside_aabb, above_aabb])

    with _raytrace_env(monkeypatch, "0"):
        cpu_solid, cpu_clip = mesh.solid_faces(pts)
    with _raytrace_env(monkeypatch, "1"):
        gpu_solid, gpu_clip = mesh.solid_faces(pts)

    np.testing.assert_array_equal(gpu_solid >= 0, cpu_solid >= 0)
    np.testing.assert_array_equal(gpu_clip >= 0, cpu_clip >= 0)
    assert not np.any(cpu_solid[600:] >= 0)
    assert not np.any(gpu_solid[600:] >= 0)


def test_hits_over_many_and_opening_cells_match_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _multi_room_mesh()
    triangles = hullfield.mesh_triangles(mesh)
    boxes = [
        np.array([-256.0, -256.0, 64.0, 64.0], dtype=np.float64),
        np.array([-64.0, -64.0, 256.0, 256.0], dtype=np.float64),
    ]
    spans = [(-32.0, 128.0), (-32.0, 256.0)]
    tiles = hullfield.tile_hits_many(triangles, boxes)

    with _raytrace_env(monkeypatch, "0"):
        batched_cpu = hullfield.hits_over_many(triangles, list(zip(tiles, spans, strict=True)))
        single_cpu = [hullfield.hits_over(triangles, t, s) for t, s in zip(tiles, spans, strict=True)]
    with _raytrace_env(monkeypatch, "1"):
        batched_gpu = hullfield.hits_over_many(triangles, list(zip(tiles, spans, strict=True)))

    for got, ref, gpu in zip(batched_cpu, single_cpu, batched_gpu, strict=True):
        np.testing.assert_array_equal(got.rays, ref.rays)
        np.testing.assert_array_equal(got.heights, ref.heights)
        np.testing.assert_array_equal(got.crossing, ref.crossing)
        np.testing.assert_array_equal(gpu.rays, ref.rays)
        np.testing.assert_array_equal(gpu.heights, ref.heights)

    # Verify _derive_sight_tiles matches direct tile_hits_many(sight, ...).
    sight = hfb.sight_triangles(triangles)
    derived = hfb._derive_sight_tiles(triangles, sight, tiles, boxes, hfb.CELL)
    direct = hfb.tile_hits_many(sight, boxes, hfb.CELL)
    for got_t, ref_t in zip(derived, direct, strict=True):
        np.testing.assert_array_equal(got_t.ids, ref_t.ids)
        np.testing.assert_array_equal(got_t.rays, ref_t.rays)
        np.testing.assert_array_equal(got_t.faces, ref_t.faces)
        np.testing.assert_array_equal(got_t.heights, ref_t.heights)

    # Verify opening_cells and unended_columns parity between CPU Embree and GPU BVH.
    normals = np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.float64)
    box_solid = Solid(
        normals,
        np.array([16.0, 0.0, 256.0, 256.0, 256.0, 256.0], dtype=np.float64),
        np.array([-256.0, -256.0, -16.0], dtype=np.float64),
        np.array([256.0, 256.0, 0.0], dtype=np.float64),
    )
    box = np.array([-256.0, -256.0, 256.0, 256.0], dtype=np.float64)
    windows = ((-32.0, 128.0), (-32.0, 256.0))
    solids: tuple[list[Solid], list[Solid]] = ([box_solid], [])

    with _raytrace_env(monkeypatch, "0"):
        cpu_cells = hfb.opening_cells(mesh, box, windows, solids, side=32)
        cpu_unended = hfb.unended_columns(mesh, box, windows, solids, side=32)
    with _raytrace_env(monkeypatch, "1"):
        gpu_cells = hfb.opening_cells(mesh, box, windows, solids, side=32)
        gpu_unended = hfb.unended_columns(mesh, box, windows, solids, side=32)

    np.testing.assert_array_equal(gpu_cells, cpu_cells)
    np.testing.assert_array_equal(gpu_unended, cpu_unended)


def test_fast_hit_order_and_more_than_match_reference() -> None:
    rng = np.random.default_rng(1234)
    n = 5000
    rays = rng.integers(0, 400, size=n, dtype=np.int64)
    faces = rng.integers(0, 1000, size=n, dtype=np.int64)
    steps = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n)
    heights = rng.choice(np.round(rng.uniform(-200.0, 200.0, size=100), 3), size=n)

    got_order = hfb._hit_order(rays, faces, steps, heights)
    depth = -np.round(heights, hfb._TIE) + 0.0
    ref_order = np.lexsort((faces, steps, depth, rays)).astype(np.int64)
    np.testing.assert_array_equal(got_order, ref_order)

    count = 512
    c1 = rng.integers(0, count, size=1500, dtype=np.int64)
    l1 = rng.uniform(0.0, 100.0, size=1500)
    h1 = l1 + rng.uniform(0.0, 30.0, size=1500)
    c2 = rng.integers(0, count, size=2000, dtype=np.int64)
    l2 = rng.uniform(0.0, 100.0, size=2000)
    h2 = l2 + rng.uniform(0.0, 30.0, size=2000)
    one = (c1, l1, h1)
    other = (c2, l2, h2)
    merged = hfb._merge_spans(other)

    ref_cols = hfb._more_than(count, one, other, other_merged=False)
    got_cols = hfb._more_than(count, one, merged, other_merged=True)
    np.testing.assert_array_equal(got_cols, ref_cols)


def test_gpu_bvh_pads_device_arrays_and_ray_chunks_for_single_compilation() -> None:
    mesh = _multi_room_mesh()
    full_intersector = JaxRayIntersector(mesh.vertices, mesh._sight_faces)
    trimmed_intersector = JaxRayIntersector(mesh.vertices, mesh._sight_faces[:-2])

    full_arrays = full_intersector._arrays()
    trimmed_arrays = trimmed_intersector._arrays()
    # Both meshes have different exact node/leaf counts, but power-of-two device padding gives identical XLA shapes.
    for arr_a, arr_b in zip(full_arrays, trimmed_arrays, strict=True):
        assert arr_a.shape == arr_b.shape
    n_nodes = full_arrays[0].shape[0]
    n_leaves = full_arrays[4].shape[0]
    assert n_nodes >= MIN_BVH_NODES
    assert (n_nodes & (n_nodes - 1)) == 0
    assert n_leaves >= MIN_BVH_LEAVES
    assert (n_leaves & (n_leaves - 1)) == 0

    # On accelerators (fixed_chunk=True), every tail chunk pads to RAY_CHUNK so XLA compiles once.
    for tail in (1, 17, 64, 513, 4096, RAY_CHUNK - 1, RAY_CHUNK):
        assert _ray_batch_size(tail, RAY_CHUNK, fixed_chunk=True) == RAY_CHUNK
    assert _ray_batch_size(17, RAY_CHUNK, fixed_chunk=False) == 64


def test_part_batch_size_and_threaded_opening_and_field_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _multi_room_mesh()
    triangles = hullfield.mesh_triangles(mesh)
    assert hfb._part_batch_size(triangles) == hfb._PART_BATCH

    # Synthetic triangle array at the large threshold bounds concurrent parts for peak RAM headroom.
    empty_b = np.zeros((0, 3), dtype=np.float64)
    empty_s = np.zeros(0, dtype=np.bool_)
    large = hfb.MeshTriangles(np.zeros((hfb._LARGE_MESH_TRIS, 3, 3)), empty_b, empty_b, empty_s)
    assert hfb._part_batch_size(large) == 2
    assert hfb._PART_BATCH == 2

    # Verify solid_faces never calls per-direction intersects_first (uses fixed-chunk fused inside_solid_faces).
    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("solid_faces must use fused inside_solid_faces or CPU Embree, not intersects_first")

    monkeypatch.setattr(JaxRayIntersector, "intersects_first", fail_if_called)

    normals = np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.float64)
    box_solid = Solid(
        normals,
        np.array([16.0, 0.0, 256.0, 256.0, 256.0, 256.0], dtype=np.float64),
        np.array([-256.0, -256.0, -16.0], dtype=np.float64),
        np.array([256.0, 256.0, 0.0], dtype=np.float64),
    )
    box = np.array([-256.0, -256.0, 256.0, 256.0], dtype=np.float64)
    windows = ((-32.0, 128.0), (-32.0, 256.0))
    solids: tuple[list[Solid], list[Solid]] = ([box_solid], [])

    with _raytrace_env(monkeypatch, "1"):
        monkeypatch.setenv("MAPGEN_HULL_LINK_WORKERS", "1")
        serial_cells = hfb.opening_cells(mesh, box, windows, solids, side=16)
        serial_unended = hfb.unended_columns(mesh, box, windows, solids, side=16)

        monkeypatch.setenv("MAPGEN_HULL_LINK_WORKERS", "4")
        threaded_cells = hfb.opening_cells(mesh, box, windows, solids, side=16)
        threaded_unended = hfb.unended_columns(mesh, box, windows, solids, side=16)

    np.testing.assert_array_equal(threaded_cells, serial_cells)
    np.testing.assert_array_equal(threaded_unended, serial_unended)

    # Verify threaded fields_from_hits matches serial fields_from_hits identically.
    boxes = [
        np.array([-256.0, -256.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 256.0, 256.0], dtype=np.float64),
    ]
    hits = hullfield.field_hits_many(triangles, [(b, (-32.0, 256.0)) for b in boxes])
    monkeypatch.setenv("MAPGEN_HULL_LINK_WORKERS", "1")
    serial_fields = hullfield.fields_from_hits(hits)
    monkeypatch.setenv("MAPGEN_HULL_LINK_WORKERS", "4")
    threaded_fields = hullfield.fields_from_hits(hits)
    for got_f, ref_f in zip(threaded_fields, serial_fields, strict=True):
        np.testing.assert_array_equal(got_f.floors, ref_f.floors)
        np.testing.assert_array_equal(got_f.free, ref_f.free)


def test_tile_field_workers_default_and_streaming_ram_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(hfb._TILE_WORKERS_ENV, raising=False)
    monkeypatch.delenv(hfb._WORKERS_CAP_ENV, raising=False)
    monkeypatch.setenv(hfb._RAY_THREADS_ENV, "16")
    # Default cap stays conservative (<= 2) even when ray threads or host CPUs are large.
    assert hfb._tile_field_workers() == hfb._DEFAULT_MAX_TILE_WORKERS == 2

    monkeypatch.setenv(hfb._WORKERS_CAP_ENV, "1")
    assert hfb._tile_field_workers() == 1

    monkeypatch.delenv(hfb._WORKERS_CAP_ENV, raising=False)
    monkeypatch.setenv(hfb._TILE_WORKERS_ENV, "3")
    assert hfb._tile_field_workers() <= 3
    assert hfb._tile_field_workers() >= 1

    # Verify _fields_for_requests streams requests in bounded batches and matches reference output.
    mesh = _multi_room_mesh()
    triangles = hullfield.mesh_triangles(mesh)
    requests = [
        (np.array([-256.0, -256.0, 0.0, 0.0], dtype=np.float64), (-32.0, 128.0)),
        (np.array([0.0, 0.0, 256.0, 256.0], dtype=np.float64), (-32.0, 128.0)),
        (np.array([-256.0, 0.0, 0.0, 256.0], dtype=np.float64), (-32.0, 256.0)),
        (np.array([0.0, -256.0, 256.0, 0.0], dtype=np.float64), (-32.0, 256.0)),
        (np.array([-128.0, -128.0, 128.0, 128.0], dtype=np.float64), (-32.0, 256.0)),
    ]
    monkeypatch.setenv(hfb._TILE_WORKERS_ENV, "2")
    seen_batch_sizes: list[int] = []
    orig_field_hits_many = hullfield.field_hits_many

    def tracked_field_hits_many(
        m: CollisionMesh | hullfield.MeshTriangles,
        reqs: list[tuple[npt.NDArray[np.float64], tuple[float, float]]],
        cell: float = hullfield.CELL,
        *,
        device_resident: bool = False,
    ) -> object:
        seen_batch_sizes.append(len(reqs))
        return orig_field_hits_many(m, reqs, cell, device_resident=device_resident)

    monkeypatch.setattr(hullfield, "field_hits_many", tracked_field_hits_many)
    streamed = hullroutes._fields_for_requests(triangles, requests)
    assert max(seen_batch_sizes) <= 2

    ref_fields = hullfield.fields_from_hits(orig_field_hits_many(triangles, requests))
    for got_f, ref_f in zip(streamed, ref_fields, strict=True):
        np.testing.assert_array_equal(got_f.floors, ref_f.floors)
        np.testing.assert_array_equal(got_f.free, ref_f.free)

    # Verify blocked_links parity between serial and bounded threaded tile-field builds.
    sim = _multi_room_sim()
    monkeypatch.setenv(hfb._TILE_WORKERS_ENV, "1")
    serial_blocked = hullroutes.blocked_links(sim, mesh, exact=True)
    monkeypatch.setenv(hfb._TILE_WORKERS_ENV, "2")
    threaded_blocked = hullroutes.blocked_links(sim, mesh, exact=True)
    assert threaded_blocked == serial_blocked


def test_jax_compilation_cache_configure_env_default_and_unwritable_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved_dir = jax.config.jax_compilation_cache_dir
    saved_min_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    try:
        for var in ("MAPGEN_JAX_CACHE", "JAX_COMPILATION_CACHE_DIR", "MAPGEN_CACHE_DIR", "XDG_CACHE_HOME"):
            monkeypatch.delenv(var, raising=False)

        # Respects existing JAX_COMPILATION_CACHE_DIR.
        explicit = tmp_path / "explicit-jax-cache"
        monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(explicit))
        configured = jaxcache.configure()
        assert configured == explicit
        assert explicit.is_dir()
        assert jax.config.jax_compilation_cache_dir == str(explicit)

        # Falls back to default cache dir when env vars are unset.
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
        monkeypatch.setenv("MAPGEN_CACHE_DIR", str(tmp_path / "mapgen-cache"))
        fallback = jaxcache.configure()
        expected_fallback = tmp_path / "mapgen-cache" / "jax"
        assert fallback == expected_fallback
        assert expected_fallback.is_dir()
        assert jax.config.jax_compilation_cache_dir == str(expected_fallback)

        # Unwritable / invalid cache path (parent is a regular file) falls back gracefully without raising.
        blocker = tmp_path / "not_a_directory"
        blocker.write_text("file", encoding="utf-8")
        monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(blocker / "jax"))
        assert jaxcache.configure() is None
        assert jax.config.jax_compilation_cache_dir == str(expected_fallback)

        # ProgramStore.put ignores OSError (e.g. read-only cache dir) without raising.
        monkeypatch.setenv("MAPGEN_JAX_CACHE_S3_DISABLE", "1")
        store = jaxcache.ProgramStore(str(expected_fallback), max_size=-1)

        def deny_write(self: Path, data: bytes) -> int:
            raise PermissionError("read-only cache")

        monkeypatch.setattr(Path, "write_bytes", deny_write)
        store.put("readonly_entry", b"payload")
        assert store.get("readonly_entry") is None
    finally:
        jax.config.update("jax_compilation_cache_dir", saved_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", saved_min_secs)


def test_resolve_map_workers_bounds_and_gpu_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert regions.resolve_map_workers(1, map_workers=3) == 1
    assert regions.resolve_map_workers(4, map_workers=2) == 2
    assert regions.resolve_map_workers(4, map_workers=1) == 1
    with pytest.raises(regions.RegionError, match="map_workers"):
        regions.resolve_map_workers(4, map_workers=0)

    # On GPU, --jobs N runs N concurrent map threads inside ONE shared CUDA/JAX process.
    monkeypatch.setattr(regions, "gpu_raytrace_enabled", lambda: True)
    assert regions.resolve_map_workers(4, jobs=1) == 1
    assert regions.resolve_map_workers(4, jobs=3) == 3
    assert regions.resolve_map_workers(2, jobs=5) == 2
    assert regions.resolve_map_workers(4) == regions.DEFAULT_GPU_MAP_WORKERS == 2
    assert regions.resolve_map_workers(1) == 1

    # On CPU, jobs stays on ProcessPoolExecutor (resolve_map_workers returns 1).
    monkeypatch.setattr(regions, "gpu_raytrace_enabled", lambda: False)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert regions.resolve_map_workers(4) == 1
    assert regions.resolve_map_workers(4, jobs=3) == 1

    # Even with GPU raytrace off, a non-CPU JAX backend with hull_links=True still shares one GPU process.
    monkeypatch.delenv("MAPGEN_SIM_DEVICE", raising=False)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert regions.resolve_map_workers(4, jobs=3, hull_links=True) == 3
    assert regions.resolve_map_workers(4, jobs=3, hull_links=False) == 1


def test_export_defaults_cuda_malloc_async_and_respects_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TF_GPU_ALLOCATOR", raising=False)
    with regions._single_process_hygiene():
        assert os.environ["TF_GPU_ALLOCATOR"] == "cuda_malloc_async"
    assert "TF_GPU_ALLOCATOR" not in os.environ

    monkeypatch.setenv("TF_GPU_ALLOCATOR", "BFC")
    with regions._single_process_hygiene():
        assert os.environ["TF_GPU_ALLOCATOR"] == "BFC"

    monkeypatch.delenv("TF_GPU_ALLOCATOR", raising=False)
    with hullroutes.pool_environment(24 * 1024**3, 2):
        assert os.environ["TF_GPU_ALLOCATOR"] == "cuda_malloc_async"
    assert "TF_GPU_ALLOCATOR" not in os.environ

    monkeypatch.setenv("TF_GPU_ALLOCATOR", "BFC")
    with hullroutes.pool_environment(24 * 1024**3, 2):
        assert os.environ["TF_GPU_ALLOCATOR"] == "BFC"


def test_export_defaults_xla_autotune_level_zero_and_respects_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Direct helper: empty, existing other flag, and explicit override.
    env: dict[str, str] = {}
    assert xlaflags.default_export_xla_flags(env) == "--xla_gpu_autotune_level=0"
    assert env["XLA_FLAGS"] == "--xla_gpu_autotune_level=0"

    env = {"XLA_FLAGS": "--foo=1"}
    assert xlaflags.default_export_xla_flags(env) == "--foo=1 --xla_gpu_autotune_level=0"
    assert env["XLA_FLAGS"] == "--foo=1 --xla_gpu_autotune_level=0"

    env = {"XLA_FLAGS": "--xla_gpu_autotune_level=4"}
    assert xlaflags.default_export_xla_flags(env) == "--xla_gpu_autotune_level=4"
    assert env["XLA_FLAGS"] == "--xla_gpu_autotune_level=4"

    env = {"XLA_FLAGS": "--foo=1 --xla_gpu_autotune_level=4"}
    assert xlaflags.default_export_xla_flags(env) == "--foo=1 --xla_gpu_autotune_level=4"

    # Single-process export hygiene: unset, existing flag, explicit override, and cleanup.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    with regions._single_process_hygiene():
        assert os.environ["XLA_FLAGS"] == "--xla_gpu_autotune_level=0"
    assert "XLA_FLAGS" not in os.environ

    monkeypatch.setenv("XLA_FLAGS", "--foo=1")
    with regions._single_process_hygiene():
        assert os.environ["XLA_FLAGS"] == "--foo=1 --xla_gpu_autotune_level=0"
    assert os.environ["XLA_FLAGS"] == "--foo=1"

    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=4")
    with regions._single_process_hygiene():
        assert os.environ["XLA_FLAGS"] == "--xla_gpu_autotune_level=4"
    assert os.environ["XLA_FLAGS"] == "--xla_gpu_autotune_level=4"

    # Worker pool environment: GPU sets autotune=0 (preserving explicit override); CPU leaves it out.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    with hullroutes.pool_environment(24 * 1024**3, 2):
        assert "--xla_gpu_autotune_level=0" in os.environ["XLA_FLAGS"].split()
    assert "XLA_FLAGS" not in os.environ

    monkeypatch.setenv("XLA_FLAGS", "--foo=1")
    with hullroutes.pool_environment(24 * 1024**3, 2):
        flags = os.environ["XLA_FLAGS"].split()
        assert "--foo=1" in flags
        assert "--xla_gpu_autotune_level=0" in flags
    assert os.environ["XLA_FLAGS"] == "--foo=1"

    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=4")
    with hullroutes.pool_environment(24 * 1024**3, 2):
        flags = os.environ["XLA_FLAGS"].split()
        assert "--xla_gpu_autotune_level=4" in flags
        assert "--xla_gpu_autotune_level=0" not in flags
    assert os.environ["XLA_FLAGS"] == "--xla_gpu_autotune_level=4"

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    with hullroutes.pool_environment(None, 2):
        assert "--xla_gpu_autotune_level=0" not in os.environ["XLA_FLAGS"].split()
    assert "XLA_FLAGS" not in os.environ


def test_gpu_jobs_flag_shares_one_process_and_matches_serial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fixtures = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "sim-cache"))
    monkeypatch.delenv("TF_GPU_ALLOCATOR", raising=False)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    corpus = tmp_path / "corpus"
    shutil.copytree(fixtures, corpus / "fixture_checkpoint")

    def copy_outside(name: str) -> Path:
        dest = tmp_path / "outside" / name
        shutil.copytree(fixtures, dest)
        for path in dest.iterdir():
            path.rename(path.with_name(path.name.replace("fixture_checkpoint", name)))
        return dest / f"{name}.bsp"

    outside = [copy_outside("fixture_gpu_job_a"), copy_outside("fixture_gpu_job_b")]

    def _forbid_process_pool(*args: object, **kwargs: object) -> object:
        raise AssertionError("ProcessPoolExecutor must not be spawned when GPU is active")

    with _raytrace_env(monkeypatch, "1"):
        serial_out = tmp_path / "serial"
        serial_files = regions.export_sources(
            corpus, serial_out, ["fixture_checkpoint"], maps=outside, hull_links=True, jobs=1
        )
        assert os.environ.get("TF_GPU_ALLOCATOR") == "cuda_malloc_async"
        assert "--xla_gpu_autotune_level=0" in os.environ.get("XLA_FLAGS", "").split()

        monkeypatch.setattr(regions, "ProcessPoolExecutor", _forbid_process_pool)
        caplog.set_level("INFO", logger="mapgen.export")
        gpu_jobs_out = tmp_path / "gpu_jobs"
        gpu_jobs_files = regions.export_sources(
            corpus, gpu_jobs_out, ["fixture_checkpoint"], maps=outside, hull_links=True, jobs=3
        )

        assert any("jobs=1" in message and "map_workers=3" in message for message in caplog.messages)
        assert [p.name for p in gpu_jobs_files] == [p.name for p in serial_files]
        assert [p.read_bytes() for p in gpu_jobs_files] == [p.read_bytes() for p in serial_files]


def test_concurrent_map_workers_export_matches_serial_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fixtures = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "sim-cache"))
    corpus = tmp_path / "corpus"
    shutil.copytree(fixtures, corpus / "fixture_checkpoint")

    def copy_outside(name: str) -> Path:
        dest = tmp_path / "outside" / name
        shutil.copytree(fixtures, dest)
        for path in dest.iterdir():
            path.rename(path.with_name(path.name.replace("fixture_checkpoint", name)))
        return dest / f"{name}.bsp"

    outside = [copy_outside("fixture_worker_a"), copy_outside("fixture_worker_b")]

    # Force JAX BVH raytracing on CPU so concurrent map threads exercise both GPU raytrace and hullroutes locks.
    with _raytrace_env(monkeypatch, "1"):
        serial_out = tmp_path / "serial"
        serial_files = regions.export_sources(
            corpus, serial_out, ["fixture_checkpoint"], maps=outside, hull_links=True, map_workers=1
        )

        seen_threads: set[int] = set()
        orig_export_one = regions._export_one

        def tracked_export_one(*args: Any, **kwargs: Any) -> Any:
            seen_threads.add(threading.get_ident())
            return orig_export_one(*args, **kwargs)

        monkeypatch.setattr(regions, "_export_one", tracked_export_one)
        caplog.set_level("INFO", logger="mapgen.export")
        concurrent_out = tmp_path / "concurrent"
        concurrent_files = regions.export_sources(
            corpus, concurrent_out, ["fixture_checkpoint"], maps=outside, hull_links=True, map_workers=2
        )

        assert len(seen_threads) >= 2
        assert any("map_workers=2" in message for message in caplog.messages)
        assert [p.name for p in concurrent_files] == [p.name for p in serial_files]
        assert [p.read_bytes() for p in concurrent_files] == [p.read_bytes() for p in serial_files]

        # Verify CLI --map-workers flag wires cleanly and matches byte-for-byte.
        cli_out = tmp_path / "cli"
        rc = cli_main(
            [
                "sim",
                "export-regions",
                "--corpus",
                str(corpus),
                "--out",
                str(cli_out),
                "--maps",
                "fixture_checkpoint",
                "--map",
                str(outside[0]),
                "--map",
                str(outside[1]),
                "--map-workers",
                "2",
            ]
        )
        assert rc == 0
        cli_files = sorted(p for p in cli_out.rglob("*") if p.is_file())
        assert [p.name for p in cli_files] == [p.name for p in serial_files]
        assert [p.read_bytes() for p in cli_files] == [p.read_bytes() for p in serial_files]


def _synthetic_box_solid_and_mesh(
    lo: npt.NDArray[np.float64], hi: npt.NDArray[np.float64], *, drop_bottom: bool = False
) -> tuple[Solid, npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    normals = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    dists = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], dtype=np.float64)
    solid = Solid(normals, dists, lo.astype(np.float64), hi.astype(np.float64))
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    if drop_bottom:
        faces = faces[2:]
    return solid, verts, faces


def test_openings_among_spatial_and_crack_optimizations_match_reference() -> None:
    """Spatial tiling, axis-box exterior-shell cracks, and span merging match unmerged reference bit-for-bit."""
    view_solids: list[Solid] = []
    clip_solids: list[Solid] = []
    # Two adjacent walls separated by a 0.5-unit crack plus overlapping multi-floor boxes.
    boxes = [
        ([0.0, 0.0, 0.0], [128.0, 128.0, 16.0]),
        ([0.0, 0.0, 16.0], [32.0, 128.0, 96.0]),
        ([32.5, 0.0, 16.0], [64.0, 128.0, 96.0]),
        ([16.0, 16.0, 48.0], [80.0, 80.0, 80.0]),
        ([512.0, 512.0, 0.0], [640.0, 640.0, 64.0]),
    ]
    for lo_l, hi_l in boxes:
        s, _, _ = _synthetic_box_solid_and_mesh(np.array(lo_l), np.array(hi_l))
        view_solids.append(s)
    # Add a rotated non-axis-aligned convex prism to exercise the general plane path.
    ang = np.deg2rad(30.0)
    rot = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    base_pts = np.array(
        [[0, 0, 0], [40, 0, 0], [40, 20, 0], [0, 20, 0], [0, 0, 40], [40, 0, 40], [40, 20, 40], [0, 20, 40]],
        dtype=np.float64,
    )
    rot_pts = base_pts @ rot.T + np.array([70.0, 40.0, 16.0])
    eq = np.unique(ConvexHull(rot_pts).equations.round(9), axis=0)
    view_solids.append(Solid(eq[:, :3], -eq[:, 3], rot_pts.min(axis=0), rot_pts.max(axis=0)))
    clip_s, _, _ = _synthetic_box_solid_and_mesh(np.array([28.0, 0.0, 16.0]), np.array([40.0, 64.0, 64.0]))
    clip_solids.append(clip_s)

    # Cells across two distant tiles to test spatial grouping + canonical key sorting.
    xs1, ys1 = np.meshgrid(np.arange(-1, 18), np.arange(-1, 18))
    xs2, ys2 = np.meshgrid(np.arange(63, 81), np.arange(63, 81))
    cells = np.vstack(
        [np.column_stack([xs1.ravel(), ys1.ravel()]), np.column_stack([xs2.ravel(), ys2.ravel()])]
    ).astype(np.int64)

    got = openings_among(view_solids, clip_solids, cells, each=hullroutes._shared_out)

    # Reference: canonical order, unmerged single-chunk solid_spans + full crack_spans (_exclude_self=False).
    canon = cells[np.argsort(_cell_keys(cells))]
    side = np.arange(OPENING_CELL)
    offsets = np.stack(np.meshgrid(side, side, indexing="ij"), axis=-1).reshape(-1, 2).astype(np.float64) + 0.5
    seen = solid_spans(view_solids, canon, offsets)
    clipped = solid_spans(clip_solids, canon, offsets)
    cracks, all_cracks = crack_spans(view_solids, clip_solids, canon, offsets, _exclude_self=False)
    ref_parts = []
    for is_clip, spans in (
        (False, both_spans(seen, cracks)),
        (True, both_spans(both_spans(seen, clipped), all_cracks)),
    ):
        cell_i, low_i, high_i, mask_i = _empty_rows(spans, len(canon), merged=False)
        ref_parts.append((_cell_keys(canon[cell_i]), low_i, high_i, mask_i, np.full(len(cell_i), is_clip)))
    expected = Openings(*(np.concatenate(col) for col in zip(*ref_parts, strict=True)))

    np.testing.assert_array_equal(got.keys, expected.keys)
    np.testing.assert_array_equal(got.low, expected.low)
    np.testing.assert_array_equal(got.high, expected.high)
    np.testing.assert_array_equal(got.mask, expected.mask)
    np.testing.assert_array_equal(got.clip, expected.clip)


def test_openings_among_vectorized_multi_bucket_and_sparse_border_parity() -> None:
    """Vectorized plane-bucketed solids, sparse missing-neighbor borders, and crack-only clips match reference."""
    rng = np.random.default_rng(123)
    view_solids: list[Solid] = []
    # Axis-aligned boxes spanning negative and positive coordinates with a 0.5-unit crack.
    for lo_l, hi_l in (
        ([-24.0, -24.0, 0.0], [32.0, 48.0, 24.0]),
        ([32.5, -16.0, 0.0], [80.0, 48.0, 32.0]),
        ([8.0, 8.0, 40.0], [56.0, 40.0, 72.0]),
    ):
        s, _, _ = _synthetic_box_solid_and_mesh(np.array(lo_l), np.array(hi_l))
        view_solids.append(s)
    # Convex solids across all plane-count buckets (<=12, 13..24, >24 planes).
    for n_pts, center in ((10, [12.0, 12.0, 28.0]), (22, [44.0, 20.0, 36.0]), (40, [24.0, -4.0, 30.0])):
        pts = rng.normal(size=(n_pts, 3))
        pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 14.0 + np.array(center)
        eq = np.unique(ConvexHull(pts).equations.round(9), axis=0)
        view_solids.append(Solid(eq[:, :3], -eq[:, 3], pts.min(axis=0), pts.max(axis=0)))
    # Clip solid placed adjacent to a cell border so it contributes via neighbor/diagonal cracks.
    clip_box, _, _ = _synthetic_box_solid_and_mesh(np.array([79.5, -16.0, 8.0]), np.array([96.0, 48.0, 48.0]))
    clip_solids = [clip_box]

    # Sparse non-contiguous cells across negative and positive coordinates (exercises missing-neighbor borders).
    xs, ys = np.meshgrid(np.arange(-3, 12), np.arange(-3, 8))
    all_cells = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.int64)
    cells = all_cells[rng.choice(len(all_cells), size=len(all_cells) // 2, replace=False)]

    got = openings_among(view_solids, clip_solids, cells, each=hullroutes._shared_out)

    canon = cells[np.argsort(_cell_keys(cells))]
    side = np.arange(OPENING_CELL)
    offsets = np.stack(np.meshgrid(side, side, indexing="ij"), axis=-1).reshape(-1, 2).astype(np.float64) + 0.5
    seen = solid_spans(view_solids, canon, offsets)
    clipped = solid_spans(clip_solids, canon, offsets)
    cracks, all_cracks = crack_spans(view_solids, clip_solids, canon, offsets, _exclude_self=False)
    ref_parts = []
    for is_clip, spans in (
        (False, both_spans(seen, cracks)),
        (True, both_spans(both_spans(seen, clipped), all_cracks)),
    ):
        cell_i, low_i, high_i, mask_i = _empty_rows(spans, len(canon), merged=False)
        ref_parts.append((_cell_keys(canon[cell_i]), low_i, high_i, mask_i, np.full(len(cell_i), is_clip)))
    expected = Openings(*(np.concatenate(col) for col in zip(*ref_parts, strict=True)))

    np.testing.assert_array_equal(got.keys, expected.keys)
    np.testing.assert_array_equal(got.low, expected.low)
    np.testing.assert_array_equal(got.high, expected.high)
    np.testing.assert_array_equal(got.mask, expected.mask)
    np.testing.assert_array_equal(got.clip, expected.clip)


def test_opening_cells_and_unended_columns_active_parts_match_full_scan() -> None:
    """Part-filtered `unended_columns` with shared `MeshTriangles` matches full standalone scan exactly."""
    view_solids = []
    verts_list = []
    faces_list = []
    v_off = 0
    # Room 1 (dirty: dropped underside), Room 2 far away (clean: closed boxes across multiple floors).
    specs = [
        ([32.0, 32.0, 32.0], [160.0, 160.0, 96.0], True),
        ([32.0, 32.0, 128.0], [160.0, 160.0, 160.0], False),
        ([1200.0, 1200.0, 0.0], [1400.0, 1400.0, 64.0], False),
        ([1220.0, 1220.0, 96.0], [1360.0, 1360.0, 144.0], False),
    ]
    for lo_l, hi_l, drop in specs:
        s, v, f = _synthetic_box_solid_and_mesh(np.array(lo_l), np.array(hi_l), drop_bottom=drop)
        view_solids.append(s)
        verts_list.append(v)
        faces_list.append(f + v_off)
        v_off += len(v)

    mesh = CollisionMesh(np.vstack(verts_list), np.vstack(faces_list))
    box = np.array([0.0, 0.0, 1500.0, 1500.0])
    windows = ((-64.0, 256.0), (-64.0, 512.0))
    solids = (view_solids, [])

    tris = hullfield.mesh_triangles(mesh)
    cells_fast, active = hullfield.opening_cells_with_parts(mesh, box, windows, solids, triangles=tris)
    cells_ref = hullfield.opening_cells(mesh, box, windows, solids)
    np.testing.assert_array_equal(cells_fast, cells_ref)
    assert any(active)
    assert not all(active)

    # Before openings are applied, both fast and full unended_columns find the exact same unended columns.
    left_before_fast = hullfield.unended_columns(
        mesh, box, windows, solids, triangles=tris, active_parts=active, opening_cell_coords=cells_fast
    )
    left_before_ref = hullfield.unended_columns(mesh, box, windows, solids)
    np.testing.assert_array_equal(left_before_fast, left_before_ref)
    assert len(left_before_fast) > 0

    # After openings are applied, both report zero unended columns.
    mesh.openings = openings_among(*solids, cells_fast, each=hullroutes._shared_out)
    tris_op = replace(tris, mesh=mesh, sight=None if tris.sight is None else replace(tris.sight, mesh=mesh))
    left_after_fast = hullfield.unended_columns(
        mesh, box, windows, solids, triangles=tris_op, active_parts=active, opening_cell_coords=cells_fast
    )
    left_after_ref = hullfield.unended_columns(mesh, box, windows, solids)
    np.testing.assert_array_equal(left_after_fast, left_after_ref)
    assert len(left_after_fast) == 0


def test_with_openings_in_process_cache_reuses_exact_result_and_invalidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """`with_openings` reuses cached `Openings` on back-to-back calls for the same BSP/mesh/extent."""
    bsp = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    hullroutes._OPENINGS_CACHE.clear()
    hullroutes._SOLIDS_CACHE.clear()

    sim = build_sim_map(bsp)
    mesh = load_collision_mesh(bsp, player_clip=True)

    calls = 0
    orig_openings_among = hullroutes.openings_among

    def counted_openings_among(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_openings_among(*args, **kwargs)

    monkeypatch.setattr(hullroutes, "openings_among", counted_openings_among)

    # First call after build_sim_map hits the cache populated inside build_sim_map (identical extent and mesh).
    opened1 = hullroutes.with_openings(sim, mesh, bsp, None)
    assert calls == 0
    assert opened1.openings is not None

    # Second call also hits cache and produces identical openings.
    opened2 = hullroutes.with_openings(sim, mesh, bsp, None)
    assert calls == 0
    assert opened2.openings is not None
    np.testing.assert_array_equal(opened1.openings.keys, opened2.openings.keys)
    np.testing.assert_array_equal(opened1.openings.mask, opened2.openings.mask)

    # Clearing cache forces recomputation and produces identical openings.
    hullroutes._OPENINGS_CACHE.clear()
    opened3 = hullroutes.with_openings(sim, mesh, bsp, None)
    assert calls == 1
    assert opened3.openings is not None
    np.testing.assert_array_equal(opened1.openings.keys, opened3.openings.keys)
    np.testing.assert_array_equal(opened1.openings.low, opened3.openings.low)
    np.testing.assert_array_equal(opened1.openings.high, opened3.openings.high)
    np.testing.assert_array_equal(opened1.openings.mask, opened3.openings.mask)
    np.testing.assert_array_equal(opened1.openings.clip, opened3.openings.clip)


def test_same_whole_and_sight_rejects_equal_length_distinct_hits() -> None:
    """`_same_whole_and_sight` does not skip `sight` when `whole` and `sight` merely have equal hit counts."""

    def quad(x0: float, y0: float, x1: float, y1: float, z: float, *, up: bool) -> tuple[np.ndarray, np.ndarray]:
        v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], np.float64)
        f = np.array([[0, 1, 2], [0, 2, 3]], np.int64) if up else np.array([[0, 3, 2], [0, 2, 1]], np.int64)
        return v, f

    # `glass` is in `whole` and excluded from `sight`; `no_floor` is excluded from `whole` and in `sight`.
    # Both have identical footprint size so both tiles have the exact same `len(rays)` on every shift.
    v1, f1 = quad(0.0, 0.0, 8.0, 8.0, 64.0, up=True)
    v2, f2 = quad(0.0, 0.0, 8.0, 8.0, 32.0, up=False)
    v3, f3 = quad(16.0, 0.0, 24.0, 8.0, 10.0, up=True)
    verts = np.vstack([v1, v2, v3])
    faces = np.vstack([f1, f2 + 4, f3 + 8])
    mesh = CollisionMesh(
        verts,
        faces,
        np.zeros(6, np.bool_),
        np.zeros(6, np.bool_),
        np.array([False, False, False, False, True, True]),
        no_floor_faces=np.array([False, False, False, False, True, True]),
        glass_faces=np.array([False, False, True, True, False, False]),
    )
    box = np.array([-8.0, -8.0, 32.0, 16.0])
    windows = ((-64.0, 128.0), (-64.0, 256.0))
    tris = hfb.mesh_triangles(mesh)
    sight = hfb.sight_triangles(tris)
    part = hfb._parts(box, hfb.PART_SIDE)[0]
    grids = hfb._half_cell_grids(part.box, [], [])
    boxes = [part.box + np.tile(shift, 2) for shift in grids.shifts]
    whole_tiles = hfb.tile_hits_many(tris, boxes, hfb.CELL, workers=1)
    sight_tiles = hfb._derive_sight_tiles(tris, sight, whole_tiles, boxes, hfb.CELL, workers=1)
    inside_cache = hfb._part_inside_cache(tris, whole_tiles, windows, workers=1)

    assert len(whole_tiles[0].rays) == len(sight_tiles[0].rays) > 0
    assert not hfb._same_whole_and_sight(
        tris,
        0,
        whole_tile=whole_tiles[0],
        sight_tile=sight_tiles[0],
        grids=grids,
        windows=windows,
        inside_cache=inside_cache,
    )


def test_empty_rows_preserves_canonical_interval_order_on_truncated_key_collision() -> None:
    """`_empty_rows` falls back to exact sort when `lo_ord >> 8` ties while `hi_ord >> 8` differs."""
    # Two spans in cell 0 producing gaps whose float32 `gap_low` values share the top 24 order bits
    # (100000.0 and 100000.5) while `gap_high` differs in opposite order.
    col = np.array([0, 0, 1, 1], np.int64)
    lo = np.array([0.0, 102000.0, 0.0, 101500.0], np.float64)
    hi = np.array([100000.0, 103000.0, 100000.5, 103000.0], np.float64)
    cell, gap_low, gap_high, _ = _empty_rows((col, lo, hi), count=1, merged=True)
    # Rows within cell 0 must be sorted strictly by (gap_low, gap_high).
    for i in range(len(cell) - 1):
        if cell[i] == cell[i + 1]:
            assert (float(gap_low[i]), float(gap_high[i])) <= (float(gap_low[i + 1]), float(gap_high[i + 1]))


def test_visible_many_borderline_fallback_matches_cpu_on_grazing_and_endpoint_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU `visible_many` and `walkable_many` match CPU Embree bit-for-bit on grazing edges, shared diagonals,
    and endpoints within `[0.001, 0.01]` of a wall at large Hammer world coordinates."""
    ox, oy = 2048.3, -1536.7
    # Vertical wall at x=ox, y in [oy, oy+128], z in [0, 128] (two triangles sharing diagonal).
    verts = np.array(
        [
            [ox, oy, 0.0],
            [ox, oy + 128.0, 0.0],
            [ox, oy + 128.0, 128.0],
            [ox, oy, 128.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    mesh = CollisionMesh(verts, faces)

    segs: list[list[list[float]]] = []
    # Grazing free boundary edges and corners of the wall.
    for eps in (-1e-3, -1e-4, -1e-5, 0.0, 1e-5, 1e-4, 1e-3):
        segs.append([[ox - 100.0, oy + eps, 64.0], [ox + 100.0, oy + eps, 64.0]])
        segs.append([[ox - 100.0, oy + 128.0 - eps, 64.0], [ox + 100.0, oy + 128.0 - eps, 64.0]])
        segs.append([[ox - 100.0, oy + 64.0, 128.0 - eps], [ox + 100.0, oy + 64.0, 128.0 - eps]])
    # Shared interior diagonal edge (must not leak through crack).
    for frac in (0.25, 0.5, 0.75):
        segs.append([[ox - 100.0, oy + 128.0 * frac, 128.0 * frac], [ox + 100.0, oy + 128.0 * frac, 128.0 * frac]])
    # Endpoints near the wall within [0.001, 0.02] to verify exact RAY_EPSILON = 0.01 inset parity.
    for dist in (0.002, 0.005, 0.009, 0.01, 0.011, 0.02):
        segs.append([[ox - dist, oy + 64.0, 64.0], [ox + 100.0, oy + 64.0, 64.0]])
        segs.append([[ox - 100.0, oy + 64.0, 64.0], [ox + dist, oy + 64.0, 64.0]])
    # Clean interior hit and clean miss (must NOT be flagged borderline).
    segs.append([[ox - 100.0, oy + 32.0, 96.0], [ox + 100.0, oy + 32.0, 96.0]])  # clean hit
    segs.append([[ox - 100.0, oy - 64.0, 64.0], [ox + 100.0, oy - 64.0, 64.0]])  # clean miss
    segments = np.array(segs, dtype=np.float64)

    with _raytrace_env(monkeypatch, "0"):
        cpu_vis = mesh.visible_many(segments)
        cpu_walk = mesh.walkable_many(segments)
    with _raytrace_env(monkeypatch, "1"):
        gpu_vis = mesh.visible_many(segments)
        gpu_walk = mesh.walkable_many(segments)

    np.testing.assert_array_equal(gpu_vis, cpu_vis)
    np.testing.assert_array_equal(gpu_walk, cpu_walk)

    # Verify XLA and Pallas-interpret agree on both visibility and borderline mask, and clean rays are not borderline.
    intersector = mesh._get_gpu_intersector()
    xla_vis, xla_border = intersector.visible_many(segments, use_pallas=False, return_borderline=True)
    pal_vis, pal_border = intersector.visible_many(segments, use_pallas=True, interpret=True, return_borderline=True)
    np.testing.assert_array_equal(pal_border, xla_border)
    np.testing.assert_array_equal(pal_vis[~xla_border], xla_vis[~xla_border])
    assert not xla_border[-2:].any()
    assert not bool(xla_vis[-2])
    assert bool(xla_vis[-1])


def test_pair_visible_many_and_ray_visibility_gpu_matches_cpu_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPU two-stage `pair_visible_many` and `with_ray_visibility` (`simray`) match CPU Embree byte-for-byte
    across XLA, Pallas-interpret, small chunk sizes, and the fixture BSP."""
    mesh = _multi_room_mesh()
    sim = _multi_room_sim()

    with _raytrace_env(monkeypatch, "0"):
        cpu_sim = sim.with_ray_visibility(mesh)
    with _raytrace_env(monkeypatch, "1"):
        gpu_sim = sim.with_ray_visibility(mesh)

    assert cpu_sim.ray_visibility is not None
    assert gpu_sim.ray_visibility is not None
    np.testing.assert_array_equal(gpu_sim.ray_visibility, cpu_sim.ray_visibility)

    # Stress Stage 1 + Stage 2 chunking and Pallas-interpret parity directly on `pair_visible_many`.
    points = np.stack([np.vstack([a.center, (np.asarray(a.center) + np.asarray(a.corners)) / 2]) for a in sim.areas])
    points[:, :, 2] += sim.eye_heights[:, None]
    n = len(sim.areas)
    src = np.array([i for i in range(n) for j in range(i + 1, n)], dtype=np.int32)
    dst = np.array([j for i in range(n) for j in range(i + 1, n)], dtype=np.int32)

    with _raytrace_env(monkeypatch, "0"):
        cpu_pairs = mesh.pair_visible_many(points, src, dst)
    intersector = mesh._get_gpu_intersector()
    for chunk_size in (16, 37, 256):
        xla_vis, xla_b = intersector.pair_visible_many(points, src, dst, chunk_size=chunk_size, use_pallas=False)
        pal_vis, pal_b = intersector.pair_visible_many(
            points, src, dst, chunk_size=chunk_size, use_pallas=True, interpret=True
        )
        np.testing.assert_array_equal(pal_b, xla_b)
        np.testing.assert_array_equal(pal_vis[~xla_b], xla_vis[~xla_b])
        np.testing.assert_array_equal(xla_vis[~xla_b], cpu_pairs[~xla_b])

    # Single-sample and empty-pair edge cases.
    one_vis, one_b = intersector.pair_visible_many(points[:, :1, :], src, dst, use_pallas=False)
    with _raytrace_env(monkeypatch, "0"):
        cpu_one = mesh.pair_visible_many(points[:, :1, :], src, dst)
    np.testing.assert_array_equal(one_vis[~one_b], cpu_one[~one_b])
    empty_vis, empty_b = intersector.pair_visible_many(points, np.zeros(0, np.int32), np.zeros(0, np.int32))
    assert len(empty_vis) == 0
    assert len(empty_b) == 0

    # Fixture BSP end-to-end `with_ray_visibility` parity.
    bsp = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    fix_sim = build_sim_map(bsp)
    fix_mesh = fix_sim.collision_mesh()
    with _raytrace_env(monkeypatch, "0"):
        fix_cpu = fix_sim.with_ray_visibility(fix_mesh)
    with _raytrace_env(monkeypatch, "1"):
        fix_gpu = fix_sim.with_ray_visibility(fix_mesh)
    assert fix_cpu.ray_visibility is not None
    assert fix_gpu.ray_visibility is not None
    np.testing.assert_array_equal(fix_gpu.ray_visibility, fix_cpu.ray_visibility)


def test_inferlinks_gpu_matches_cpu_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """`with_inferred_walk_links` produces identical inferred edges under CPU and GPU raytracing."""
    from mapgen.sim.inferlinks import with_inferred_walk_links  # noqa: PLC0415

    bsp = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    fix_sim = build_sim_map(bsp)
    base_edges = tuple(e for e in fix_sim.edges if not e.inferred)
    base_sim = replace(fix_sim, edges=base_edges)
    clip_mesh = load_collision_mesh(bsp, player_clip=True)

    with _raytrace_env(monkeypatch, "0"):
        cpu_linked = with_inferred_walk_links(base_sim, clip_mesh)
    with _raytrace_env(monkeypatch, "1"):
        gpu_linked = with_inferred_walk_links(base_sim, clip_mesh)

    assert gpu_linked.edges == cpu_linked.edges
