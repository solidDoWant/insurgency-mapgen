"""Parity and hygiene tests for GPU hullfield layer scanning, GPU inside-solid raytracing, and export RSS hygiene."""

from __future__ import annotations

import os
from unittest import mock

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import _hullfield_build as hfb
from mapgen.sim import hullfield, hullroutes, regions
from mapgen.sim._hullfield_build import LAYERS, OPEN, FieldHits, ThinWalls
from mapgen.sim._hullfield_gpu import (
    depths_gpu,
    fill_fields_batch_gpu_device,
    fill_layers_batch_gpu,
    stand_thin_walls_gpu,
    vertical_hits_chunk_gpu,
)
from mapgen.sim.gpu_raytrace import SOLID_RAY_CHUNK, JaxRayIntersector
from mapgen.sim.hullfield import _field_from_hits_one, _finish_field_from_layers
from mapgen.sim.map import SimArea, SimEdge, SimMap


def _box_mesh(
    bounds_list: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    *,
    clip_mask: list[bool] | None = None,
) -> CollisionMesh:
    """Build a closed outward-wound CollisionMesh from axis-aligned boxes."""
    verts_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    clip_all: list[np.ndarray] = []
    base = 0
    for idx, (lo, hi) in enumerate(bounds_list):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        v = np.array(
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
        # Outward-facing counter-clockwise triangles for each of the 6 faces.
        f = (
            np.array(
                [
                    [0, 2, 1],
                    [0, 3, 2],  # bottom (-z)
                    [4, 5, 6],
                    [4, 6, 7],  # top (+z)
                    [0, 1, 5],
                    [0, 5, 4],  # front (-y)
                    [2, 3, 7],
                    [2, 7, 6],  # back (+y)
                    [0, 4, 7],
                    [0, 7, 3],  # left (-x)
                    [1, 2, 6],
                    [1, 6, 5],  # right (+x)
                ],
                dtype=np.int64,
            )
            + base
        )
        verts_all.append(v)
        faces_all.append(f)
        is_clip = bool(clip_mask[idx]) if clip_mask is not None else False
        clip_all.append(np.full(len(f), is_clip, dtype=np.bool_))
        base += len(v)
    return CollisionMesh(
        np.concatenate(verts_all, axis=0),
        np.concatenate(faces_all, axis=0),
        clip_faces=np.concatenate(clip_all, axis=0),
    )


def test_single_process_hygiene_sets_thread_caps_and_restores_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "16")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    with regions._single_process_hygiene():
        assert os.environ["OMP_NUM_THREADS"] == "1"
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
        assert os.environ["MKL_NUM_THREADS"] == "1"
        assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"

    assert "OMP_NUM_THREADS" not in os.environ
    assert os.environ["OPENBLAS_NUM_THREADS"] == "16"
    assert "MKL_NUM_THREADS" not in os.environ
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ


def test_single_process_hygiene_preserves_explicit_preallocate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    with regions._single_process_hygiene():
        assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"


def test_blocked_links_clears_caches_only_on_top_level_call() -> None:
    mesh = _box_mesh([((-200.0, -200.0, -16.0), (200.0, 200.0, 0.0))])
    area_a = SimArea(
        id=1,
        center=(-64.0, 0.0, 0.0),
        corners=((-96.0, -32.0, 0.0), (-32.0, -32.0, 0.0), (-32.0, 32.0, 0.0), (-96.0, 32.0, 0.0)),
        attributes=0,
        place="",
    )
    area_b = SimArea(
        id=2,
        center=(64.0, 0.0, 0.0),
        corners=((32.0, -32.0, 0.0), (96.0, -32.0, 0.0), (96.0, 32.0, 0.0), (32.0, 32.0, 0.0)),
        attributes=0,
        place="",
    )
    sim = SimMap(
        map_name="tiny_flat",
        nav_sha256="0" * 64,
        attacking_team=2,
        areas=(area_a, area_b),
        edges=(SimEdge(source=1, target=2, distance=128.0, seconds=1.0, kind="walk"),),
        visibility=np.ones((2, 1), dtype=np.uint8),
        stages=(),
    )
    with (
        mock.patch.object(hullroutes.jax, "clear_caches") as clear_mock,
        mock.patch.object(hullroutes, "trim_heap") as trim_mock,
    ):
        hullroutes.blocked_links(sim, mesh, exact=False, _top_level=False)
        assert clear_mock.call_count == 0
        nested_trims = trim_mock.call_count

        trim_mock.reset_mock()
        fresh_mesh = _box_mesh([((-200.0, -200.0, -16.0), (200.0, 200.0, 0.0))])
        hullroutes.blocked_links(sim, fresh_mesh, exact=False, _top_level=True)
        assert clear_mock.call_count == 1
        assert trim_mock.call_count == nested_trims + 1


def test_gpu_layer_scan_matches_cpu_on_synthetic_hits_with_repeats_and_overflow() -> None:
    crossing = np.array([1, -1, 0, 1], dtype=np.int64)
    walkable = np.array([True, False, True, False], dtype=np.bool_)

    # Part 0: repeats (shared edge), solid interior, low-headroom skip, and 6-floor overflow (> LAYERS).
    rays_0 = np.array(
        [
            0,
            0,
            1,
            1,
            1,
            1,
            2,
            2,
            2,
            2,
            2,
            2,
            3,
            3,
            3,
        ],
        dtype=np.int64,
    )
    faces_0 = np.array([1, 0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0], dtype=np.int64)
    heights_0 = np.array(
        [
            100.0,
            0.0,
            200.0,
            100.0,
            100.0,
            40.0,
            300.0,
            240.0,
            180.0,
            120.0,
            60.0,
            0.0,
            10.0,
            0.0,
            -80.0,
        ],
        dtype=np.float64,
    )
    inner_0 = np.array(
        [True, True, False, False, False, True, True, True, True, True, True, True, True, True, True],
        dtype=np.bool_,
    )
    walked_0 = np.array([[[0.0, 0.0, 60.0], [32.0, 0.0, 60.0], [32.0, 32.0, 60.0], [0.0, 32.0, 60.0]]])
    part_0 = FieldHits(
        np.array([0.0, 0.0], dtype=np.float32),
        2,
        2,
        rays_0,
        faces_0,
        heights_0,
        crossing,
        walkable,
        inner=inner_0,
        walked=walked_0,
    )

    # Part 1: empty hits.
    part_1 = FieldHits(
        np.array([16.0, 16.0], dtype=np.float32),
        2,
        2,
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.float64),
        crossing,
        walkable,
    )

    # Part 2: unsorted rays & negative heights.
    rays_2 = np.array([3, 0, 3, 0, 2], dtype=np.int64)
    faces_2 = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    heights_2 = np.array([-120.5, -50.25, -40.5, 80.75, 250.0], dtype=np.float64)
    part_2 = FieldHits(
        np.array([-64.0, -64.0], dtype=np.float32),
        2,
        2,
        rays_2,
        faces_2,
        heights_2,
        crossing,
        walkable,
    )

    parts = [part_0, part_1, part_2]
    cpu_fields = [_field_from_hits_one(p) for p in parts]
    gpu_layers = fill_layers_batch_gpu(parts, interpret=True)
    gpu_fields = [_finish_field_from_layers(p, fl, fr) for p, (fl, fr) in zip(parts, gpu_layers, strict=True)]

    for cpu_f, gpu_f in zip(cpu_fields, gpu_fields, strict=True):
        np.testing.assert_array_equal(gpu_f.floors, cpu_f.floors)
        np.testing.assert_array_equal(gpu_f.free, cpu_f.free)
    # Overflow cell in part 0 must have picked 4 layers including the walked area height (60.0).
    assert 60.0 in gpu_fields[0].floors[1, 0]
    assert gpu_fields[2].free[1, 0, 0] == OPEN


def test_gpu_layer_scan_matches_cpu_on_corridor_mesh() -> None:
    # Multi-story corridor with floor, walls, ceiling, and upper balcony.
    mesh = _box_mesh(
        [
            ((-160.0, -80.0, -16.0), (160.0, 80.0, 0.0)),  # ground floor
            ((-160.0, -80.0, 0.0), (160.0, -64.0, 160.0)),  # south wall
            ((-160.0, 64.0, 0.0), (160.0, 80.0, 160.0)),  # north wall
            ((-160.0, -80.0, 160.0), (160.0, 80.0, 176.0)),  # roof
            ((-40.0, -64.0, 80.0), (40.0, 64.0, 96.0)),  # mid-level bridge
        ]
    )
    tris = hullfield.mesh_triangles(mesh)
    requests = [
        (np.array([-160.0, -80.0, 160.0, 80.0]), (-32.0, 200.0)),
        (np.array([-80.0, -80.0, 80.0, 80.0]), (-16.0, 140.0)),
    ]
    parts = hullfield.field_hits_many(tris, requests)
    cpu_fields = [_field_from_hits_one(p) for p in parts]
    gpu_layers = fill_layers_batch_gpu(parts, interpret=True)
    gpu_fields = [_finish_field_from_layers(p, fl, fr) for p, (fl, fr) in zip(parts, gpu_layers, strict=True)]

    for cpu_f, gpu_f in zip(cpu_fields, gpu_fields, strict=True):
        np.testing.assert_array_equal(gpu_f.floors, cpu_f.floors)
        np.testing.assert_array_equal(gpu_f.free, cpu_f.free)
        assert cpu_f.floors.shape[2] == LAYERS


def test_gpu_solid_faces_matches_cpu_embree_including_touching_and_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two touching solid boxes + one player-clip box.
    mesh = _box_mesh(
        [
            ((0.0, 0.0, 0.0), (64.0, 64.0, 64.0)),
            ((64.0, 0.0, 0.0), (128.0, 64.0, 64.0)),
            ((0.0, 80.0, 0.0), (64.0, 144.0, 64.0)),
        ],
        clip_mask=[False, False, True],
    )
    xs = np.linspace(-16.0, 144.0, 11)
    ys = np.linspace(-16.0, 160.0, 11)
    zs = np.array([-8.0, 32.0, 72.0])
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "0")
    cpu_solid, cpu_clip = mesh.solid_faces(grid)

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "1")
    gpu_solid, gpu_clip = mesh.solid_faces(grid)

    np.testing.assert_array_equal(gpu_solid >= 0, cpu_solid >= 0)
    np.testing.assert_array_equal(gpu_clip >= 0, cpu_clip >= 0)
    assert int((cpu_solid >= 0).sum()) > 0
    assert int((cpu_clip >= 0).sum()) > 0


def test_pallas_first_hit_face_matches_xla_and_embree() -> None:
    mesh = _box_mesh(
        [
            ((-64.0, -64.0, 0.0), (64.0, 64.0, 32.0)),
            ((-32.0, -32.0, 48.0), (32.0, 32.0, 96.0)),
        ]
    )
    rng = np.random.default_rng(42)
    origins = rng.uniform(-100.0, 100.0, size=(96, 3))
    dirs = rng.normal(size=(96, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    intersector = JaxRayIntersector(mesh.vertices, mesh.faces)
    xla_faces = intersector.intersects_first(origins, dirs, use_pallas=False)
    pallas_faces = intersector.intersects_first(origins, dirs, use_pallas=True, interpret=True)

    np.testing.assert_array_equal(pallas_faces, xla_faces)
    assert int((pallas_faces >= 0).sum()) > 0


def test_gpu_vertical_hits_matches_cpu_on_synthetic_sloped_and_thin_triangles() -> None:
    # Include large world offsets (>8000) to verify float32 xy recentering, horizontal quads, sloped ramp,
    # thin fence top (narrower than CELL=8), boundary-aligned edges, and a degenerate triangle.
    base_x, base_y = 8192.0, -7680.0
    tris = np.array(
        [
            # Horizontal floor quad (2 tris)
            [
                [base_x + 0.0, base_y + 0.0, 128.5],
                [base_x + 64.0, base_y + 0.0, 128.5],
                [base_x + 64.0, base_y + 64.0, 128.5],
            ],
            [
                [base_x + 0.0, base_y + 0.0, 128.5],
                [base_x + 64.0, base_y + 64.0, 128.5],
                [base_x + 0.0, base_y + 64.0, 128.5],
            ],
            # Sloped ramp triangle
            [
                [base_x + 8.0, base_y + 8.0, 0.0],
                [base_x + 56.0, base_y + 8.0, 24.0],
                [base_x + 56.0, base_y + 56.0, 48.0],
            ],
            # Thin flat fence top (2 units wide < CELL=8, centered between grid lines)
            [
                [base_x + 19.0, base_y + 0.0, 64.0],
                [base_x + 21.0, base_y + 0.0, 64.0],
                [base_x + 21.0, base_y + 48.0, 64.0],
            ],
            # Degenerate zero-area triangle
            [
                [base_x + 10.0, base_y + 10.0, 10.0],
                [base_x + 20.0, base_y + 10.0, 10.0],
                [base_x + 30.0, base_y + 10.0, 10.0],
            ],
        ],
        dtype=np.float64,
    )
    flat = np.array([True, True, False, True, True], dtype=np.bool_)
    cell_f = 8.0
    box_corner = np.array([base_x - 0.5, base_y - 0.5], dtype=np.float64)
    nx, ny = 10, 10
    low = tris[:, :, :2].min(axis=1)
    high = tris[:, :, :2].max(axis=1)
    spans = high - low
    thin_margin = np.maximum(cell_f - spans, 0.0) / 2
    margin = np.where(flat[:, None], thin_margin, 0.0)
    thin_face = flat & (spans.min(axis=1) < cell_f)
    box = np.repeat(box_corner[None], len(tris), axis=0)
    grid_max = np.repeat(np.array([[nx - 1, ny - 1]], dtype=np.int64), len(tris), axis=0)
    lo = np.maximum(np.floor((low - margin - box) / cell_f).astype(np.int64), 0)
    hi = np.minimum(np.floor((high + margin - box) / cell_f).astype(np.int64), grid_max)
    counts = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0) * np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    width = np.maximum(hi[:, 1] - lo[:, 1] + 1, 1)
    rows_i64 = np.full(len(tris), ny, dtype=np.int64)
    part = np.flatnonzero(counts > 0)

    cpu_hits = hfb._hits_chunk_np(
        part,
        tri=tris,
        low=low,
        high=high,
        thin_margin=thin_margin,
        thin_face=thin_face,
        lo=lo,
        width=width,
        counts=counts,
        box=box,
        rows_i64=rows_i64,
        cell_f=cell_f,
    )
    handled, gpu_hits = vertical_hits_chunk_gpu(
        part,
        tri=tris,
        low=low,
        high=high,
        thin_margin=thin_margin,
        thin_face=thin_face,
        lo=lo,
        width=width,
        counts=counts,
        box=box,
        rows_i64=rows_i64,
        cell_f=cell_f,
        interpret=True,
    )
    assert handled
    assert cpu_hits is not None
    assert gpu_hits is not None
    np.testing.assert_array_equal(gpu_hits[0], cpu_hits[0])
    np.testing.assert_array_equal(gpu_hits[1], cpu_hits[1])
    np.testing.assert_allclose(gpu_hits[2], cpu_hits[2], atol=1e-4, rtol=0.0)
    np.testing.assert_array_equal(gpu_hits[3], cpu_hits[3])
    # Thin fence triangle (index 3) must produce hits with inner=False.
    thin_mask = gpu_hits[1] == 3
    assert int(thin_mask.sum()) > 0
    assert not np.any(gpu_hits[3][thin_mask])


def test_gpu_vertical_hits_matches_cpu_on_corridor_mesh() -> None:
    mesh = _box_mesh(
        [
            ((-160.0, -80.0, -16.0), (160.0, 80.0, 0.0)),
            ((-160.0, -80.0, 0.0), (160.0, -64.0, 160.0)),
            ((-160.0, 64.0, 0.0), (160.0, 80.0, 160.0)),
            ((-160.0, -80.0, 160.0), (160.0, 80.0, 176.0)),
            ((-40.0, -64.0, 80.0), (40.0, 64.0, 96.0)),
        ]
    )
    tris = hullfield.mesh_triangles(mesh)
    box = np.array([-160.0, -80.0, 160.0, 80.0], dtype=np.float64)
    nw_ids, nw_nz, _, _ = hfb._non_wall_index(tris)
    corner, nx, ny = hfb._grid(box, hfb.CELL)
    grid_box = np.array([corner[0], corner[1], box[2], box[3]], dtype=np.float64)
    items = [(tris.tri[nw_ids], grid_box, nx, ny, hfb._may_widen(tris, nw_ids, nw_nz, hfb.CELL))]

    cpu_res = hfb._vertical_hits_many(items, hfb.CELL, workers=1)[0]
    with (
        mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=True),
        mock.patch("mapgen.sim._hullfield_gpu._GPU_RASTER_MIN_PAIRS", 1),
        mock.patch(
            "mapgen.sim._hullfield_gpu.vertical_hits_chunk_gpu",
            side_effect=lambda *args, **kwargs: vertical_hits_chunk_gpu(*args, **kwargs, interpret=True),
        ),
    ):
        gpu_res = hfb._vertical_hits_many(items, hfb.CELL, workers=1)[0]

    np.testing.assert_array_equal(gpu_res[0], cpu_res[0])
    np.testing.assert_array_equal(gpu_res[1], cpu_res[1])
    np.testing.assert_array_equal(gpu_res[2], cpu_res[2])
    np.testing.assert_array_equal(gpu_res[3], cpu_res[3])


def test_gpu_depths_matches_cpu_with_repeats_ties_and_start() -> None:
    rng = np.random.default_rng(99)
    n_rays = 64
    n_hits = 500
    crossing = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_hits)
    walkable = rng.choice(np.array([False, True], dtype=np.bool_), size=n_hits)
    rays = rng.integers(0, n_rays, size=n_hits, dtype=np.int64)
    # Unique face per hit (matching a real mesh where each ray crosses a face at most once).
    faces = np.arange(n_hits, dtype=np.int64)
    # Quantized heights with deliberate ties at _TIE=3 and negative values.
    heights = rng.choice(np.round(rng.uniform(-250.0, 250.0, size=25), 3), size=n_hits)
    inner = rng.choice(np.array([False, True], dtype=np.bool_), size=n_hits)

    for use_inner in (False, True):
        hits = FieldHits(
            np.array([0.0, 0.0], dtype=np.float32),
            8,
            8,
            rays,
            faces,
            heights,
            crossing,
            walkable,
            inner=inner if use_inner else None,
        )
        some = np.arange(n_hits, dtype=np.int64)
        for start in (None, rng.integers(0, 3, size=n_rays, dtype=np.int64)):
            cpu_out = hfb._depths(hits, some, start)
            gpu_out = depths_gpu(hits, some, start)
            assert gpu_out is not None
            for got, expected in zip(gpu_out, cpu_out, strict=True):
                np.testing.assert_array_equal(got, expected)


def test_fixed_chunk_gpu_solid_faces_pallas_and_xla_match_cpu_embree(monkeypatch: pytest.MonkeyPatch) -> None:
    # Touching solids + clip solid + corridor room.
    mesh = _box_mesh(
        [
            ((0.0, 0.0, 0.0), (64.0, 64.0, 64.0)),
            ((64.0, 0.0, 0.0), (128.0, 64.0, 64.0)),
            ((128.0, 0.0, 0.0), (192.0, 64.0, 64.0)),
            ((0.0, 80.0, 0.0), (64.0, 144.0, 64.0)),
            ((64.0, 80.0, 0.0), (128.0, 144.0, 64.0)),
        ],
        clip_mask=[False, False, False, True, True],
    )
    rng = np.random.default_rng(314)
    pts = np.vstack(
        [
            rng.uniform([-16.0, -16.0, -8.0], [208.0, 160.0, 72.0], size=(210, 3)),
            np.array([[32.0, 32.0, 32.0], [96.0, 32.0, 32.0], [160.0, 32.0, 32.0], [32.0, 112.0, 32.0]]),
        ]
    )

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "0")
    cpu_solid, cpu_clip = mesh.solid_faces(pts)

    # Verify fused Pallas kernel (interpret=True) with tail chunk (inactive blocks exit via n_active).
    solid_faces_idx = np.flatnonzero(~mesh.clip_faces & ~mesh.sheet_faces)
    clip_faces_idx = np.flatnonzero(mesh.clip_faces & ~mesh.sheet_faces)
    solid_bvh = JaxRayIntersector(mesh.vertices, mesh.faces[solid_faces_idx], face_ids=solid_faces_idx.astype(np.int32))
    clip_bvh = JaxRayIntersector(mesh.vertices, mesh.faces[clip_faces_idx], face_ids=clip_faces_idx.astype(np.int32))
    from mapgen.geometry.collision import _INSIDE_DIRECTIONS, _MOST_TOUCHING, _TOUCHING  # noqa: PLC0415

    pallas_solid = solid_bvh.inside_solid_faces(
        pts,
        _INSIDE_DIRECTIONS,
        touching=_TOUCHING,
        most_touching=_MOST_TOUCHING,
        chunk_size=128,
        use_pallas=True,
        interpret=True,
    )
    pallas_clip = clip_bvh.inside_solid_faces(
        pts,
        _INSIDE_DIRECTIONS,
        touching=_TOUCHING,
        most_touching=_MOST_TOUCHING,
        chunk_size=128,
        use_pallas=True,
        interpret=True,
    )
    np.testing.assert_array_equal(pallas_solid >= 0, cpu_solid >= 0)
    np.testing.assert_array_equal(pallas_clip >= 0, cpu_clip >= 0)
    assert int((cpu_solid >= 0).sum()) > 0
    assert int((cpu_clip >= 0).sum()) > 0

    # Verify CollisionMesh caches at most 2 static BVHs (clip=False, clip=True) and never calls intersects_first.
    def fail_intersects_first(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("solid_faces must use fused inside_solid_faces, not intersects_first")

    monkeypatch.setattr(JaxRayIntersector, "intersects_first", fail_intersects_first)
    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "1")
    gpu_solid, gpu_clip = mesh.solid_faces(pts)
    np.testing.assert_array_equal(gpu_solid >= 0, cpu_solid >= 0)
    np.testing.assert_array_equal(gpu_clip >= 0, cpu_clip >= 0)
    assert set(mesh._inside_gpu_intersector.keys()) <= {False, True}
    assert SOLID_RAY_CHUNK == 65_536


def test_gpu_stand_thin_walls_matches_cpu_for_standing_hanging_and_multi_layer() -> None:
    import jax  # noqa: PLC0415

    nx, ny = 4, 4
    floors = np.full((nx, ny, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((nx, ny, LAYERS), dtype=np.float32)
    # Cell (0,0) and open neighbor (0,1): floor at 0 with 200 room, second floor at 220 with 100 room.
    floors[0, 0, :2] = [0.0, 220.0]
    free[0, 0, :2] = [200.0, 100.0]
    floors[0, 1, 0] = 0.0
    free[0, 1, 0] = 200.0
    # Cell (1,0): standing wall with open_side via other=-1 (grid border).
    floors[1, 0, 0] = 10.0
    free[1, 0, 0] = 120.0
    # Cell (2,0) with closed neighbor (2,1) (no floor there -> wall should be skipped).
    floors[2, 0, 0] = 0.0
    free[2, 0, 0] = 120.0
    # Cell (3,0): full-height blocking thin wall (high >= roof).
    floors[3, 0, 0] = 0.0
    free[3, 0, 0] = 60.0

    # Thin walls:
    # 1. Hanging wall on (0,0) z=30..60 (low > 0+18, roof-high=140 >= 24 -> lowers roof & inserts floor at 60)
    # 2. Overlapping/adjacent piece on (0,0) from z=59.995..70 (merges with #1 via _EDGE_GAP -> single span 30..70)
    # 3. Standing wall on (1,0) from z=10..50 (raises floor to 50, free becomes 80)
    # 4. Wall on (2,0) with closed neighbor (2,1) -> ignored
    # 5. Full-blocking wall on (3,0) from z=0..80 -> sets free to 0
    walls = ThinWalls(
        rays=np.array([0, 0, 4, 8, 12], dtype=np.int64),
        other=np.array([1, 1, -1, 9, -1], dtype=np.int64),
        low=np.array([30.0, 59.995, 10.0, 0.0, 0.0], dtype=np.float64),
        high=np.array([60.0, 70.0, 50.0, 80.0, 80.0], dtype=np.float64),
    )

    cpu_fl, cpu_fr = floors.copy(), free.copy()
    hfb._stand_thin_walls(cpu_fl, cpu_fr, walls, None)

    gpu_fl_d, gpu_fr_d = stand_thin_walls_gpu(jax.device_put(floors), jax.device_put(free), walls, interpret=True)
    np.testing.assert_allclose(np.asarray(gpu_fl_d), cpu_fl, rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(gpu_fr_d), cpu_fr, rtol=0.0, atol=1e-4)
    # Verify hanging wall inserted a new floor at 70.0 in cell (0,0) sorted between 0.0 and 220.0.
    assert np.isclose(np.asarray(gpu_fl_d)[0, 0, 1], 70.0, atol=1e-3)
    assert np.isclose(np.asarray(gpu_fl_d)[0, 0, 2], 220.0, atol=1e-3)


def test_device_resident_field_handoff_to_walk_jobs_matches_cpu() -> None:
    import jax  # noqa: PLC0415

    # Corridor with a thin partition wall (4u thick < CELL=8) and full-height outer walls.
    mesh = _box_mesh(
        [
            ((-160.0, -80.0, -16.0), (160.0, 80.0, 0.0)),  # floor
            ((-160.0, -80.0, 0.0), (160.0, -64.0, 160.0)),  # south wall
            ((-160.0, 64.0, 0.0), (160.0, 80.0, 160.0)),  # north wall
            ((-2.0, -64.0, 0.0), (2.0, 16.0, 120.0)),  # thin partition wall (< CELL=8)
        ]
    )
    tris = hullfield.mesh_triangles(mesh)
    requests = [
        (np.array([-160.0, -80.0, 160.0, 80.0]), (-32.0, 140.0)),
        (np.array([-128.0, -80.0, 128.0, 80.0]), (-32.0, 140.0)),
    ]
    parts = hullfield.field_hits_many(tris, requests)
    cpu_fields = [_field_from_hits_one(p) for p in parts]
    dev_grids = fill_fields_batch_gpu_device(parts, interpret=True)

    for cpu_f, (fl_d, fr_d, orig) in zip(cpu_fields, dev_grids, strict=True):
        assert isinstance(fl_d, jax.Array)
        assert isinstance(fr_d, jax.Array)
        np.testing.assert_allclose(np.asarray(fl_d), cpu_f.floors, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(np.asarray(fr_d), cpu_f.free, rtol=0.0, atol=1e-4)
        np.testing.assert_array_equal(orig, cpu_f.origin)

    # Feed device-resident grids directly into _walk_jobs and _standing_jobs and verify parity with CPU grids.
    starts = np.array([[-96.0, -24.0, 0.0], [-96.0, 40.0, 0.0]], dtype=np.float32)
    ends = np.array([[96.0, -24.0, 0.0], [96.0, 40.0, 0.0]], dtype=np.float32)
    cpu_walk = hullroutes._walk_jobs([((f.floors, f.free, f.origin), starts, ends, 64) for f in cpu_fields])
    gpu_walk = hullroutes._walk_jobs([(g, starts, ends, 64) for g in dev_grids])
    for got, exp in zip(gpu_walk, cpu_walk, strict=True):
        np.testing.assert_array_equal(got, exp)

    cpu_stand = hullroutes._standing_jobs([((f.floors, f.free, f.origin), starts) for f in cpu_fields])
    gpu_stand = hullroutes._standing_jobs([(g, starts) for g in dev_grids])
    for got, exp in zip(gpu_stand, cpu_stand, strict=True):
        np.testing.assert_array_equal(got, exp)


def _sorted_thin_walls(tw: ThinWalls) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(tw.rays) == 0:
        return tw.rays, tw.other, tw.low, tw.high
    order = np.lexsort((np.round(tw.high, 4), np.round(tw.low, 4), tw.other, tw.rays))
    return tw.rays[order], tw.other[order], tw.low[order], tw.high[order]


def test_gpu_thin_walls_batch_matches_cpu() -> None:
    from mapgen.sim._hullfield_gpu_raster import thin_walls_batch_gpu  # noqa: PLC0415

    # Include large world offsets (>8000) to verify double-float precision, x-axis and y-axis thin walls,
    # a wall straddling a grid point (other == -1), and a box with no walls.
    bx, by = 8192.0, -7680.0
    mesh = _box_mesh(
        [
            ((bx - 160.0, by - 160.0, -16.0), (bx + 160.0, by + 160.0, 0.0)),  # floor
            ((bx + 2.0, by - 64.0, 0.0), (bx + 6.0, by + 64.0, 120.0)),  # thin x-wall (4u)
            ((bx - 64.0, by + 18.0, 24.0), (bx + 64.0, by + 21.0, 96.0)),  # hanging thin y-wall (3u)
            ((bx + 31.0, by - 32.0, 0.0), (bx + 34.0, by + 32.0, 80.0)),  # straddles x=bx+31.5 (other=-1)
        ]
    )
    tris = hullfield.mesh_triangles(mesh)
    boxes = [
        np.array([bx - 80.0, by - 80.0, bx + 80.0, by + 80.0], dtype=np.float64),
        np.array([bx + 0.0, by - 40.0, bx + 48.0, by + 48.0], dtype=np.float64),
        np.array([bx + 400.0, by + 400.0, bx + 464.0, by + 464.0], dtype=np.float64),  # empty box
    ]
    grids = []
    cpu_walls = []
    for box in boxes:
        corner, nx, ny = hfb._grid(box, hfb.CELL)
        origin = corner.astype(np.float32)
        grids.append((origin, nx, ny))
        cpu_walls.append(hfb._thin_walls(tris, origin, nx, ny, hfb.CELL))

    gpu_walls = thin_walls_batch_gpu(tris, grids, hfb.CELL, interpret=True)
    assert len(gpu_walls) == len(cpu_walls)
    assert sum(len(w.rays) for w in cpu_walls) > 0
    assert len(gpu_walls[2].rays) == 0

    for gpu_w, cpu_w in zip(gpu_walls, cpu_walls, strict=True):
        gr, go, gl, gh = _sorted_thin_walls(gpu_w)
        cr, co, cl, ch = _sorted_thin_walls(cpu_w)
        np.testing.assert_array_equal(gr, cr)
        np.testing.assert_array_equal(go, co)
        np.testing.assert_allclose(gl, cl, atol=1e-4, rtol=0.0)
        np.testing.assert_allclose(gh, ch, atol=1e-4, rtol=0.0)


def test_gpu_upright_walls_batch_matches_cpu() -> None:
    from mapgen.sim._hullfield_gpu_raster import upright_walls_batch_gpu  # noqa: PLC0415

    bx, by = -4096.0, 6144.0
    # Two overlapping vertical displacement quads (should join via _SAME) + one steep narrow diagonal sheet.
    verts = np.array(
        [
            # Vertical displacement sheet 1 (z=0..64)
            [bx + 10.0, by + 0.0, 0.0],
            [bx + 10.0, by + 48.0, 0.0],
            [bx + 10.0, by + 48.0, 64.0],
            [bx + 10.0, by + 0.0, 64.0],
            # Overlapping vertical displacement sheet 2 (z=63.5..128)
            [bx + 10.0, by + 0.0, 63.5],
            [bx + 10.0, by + 48.0, 63.5],
            [bx + 10.0, by + 48.0, 128.0],
            [bx + 10.0, by + 0.0, 128.0],
            # Steep narrow sloped sheet (shadow width < CELL=8, nz < 0.7)
            [bx + 30.0, by + 8.0, 10.0],
            [bx + 33.0, by + 8.0, 70.0],
            [bx + 33.0, by + 40.0, 70.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [8, 9, 10],
        ],
        dtype=np.int64,
    )
    mesh = CollisionMesh(verts, faces, sheet_faces=np.ones(len(faces), dtype=np.bool_))
    tris = hullfield.mesh_triangles(mesh)
    boxes = [
        np.array([bx - 16.0, by - 16.0, bx + 64.0, by + 64.0], dtype=np.float64),
        np.array([bx + 200.0, by + 200.0, bx + 264.0, by + 264.0], dtype=np.float64),  # empty
    ]
    cpu_walls = [hfb._upright_walls(tris, b, hfb.CELL) for b in boxes]
    gpu_walls = upright_walls_batch_gpu(tris, boxes, hfb.CELL, interpret=True)

    assert len(cpu_walls[0].rays) > 0
    assert len(gpu_walls[1].rays) == 0
    for gpu_w, cpu_w in zip(gpu_walls, cpu_walls, strict=True):
        np.testing.assert_array_equal(gpu_w.rays, cpu_w.rays)
        np.testing.assert_allclose(gpu_w.low, cpu_w.low, atol=1e-4, rtol=0.0)
        np.testing.assert_allclose(gpu_w.high, cpu_w.high, atol=1e-4, rtol=0.0)
        np.testing.assert_array_equal(gpu_w.triangle, cpu_w.triangle)


def test_gpu_vram_field_hits_many_to_device_grids_matches_cpu() -> None:
    import jax  # noqa: PLC0415

    from mapgen.sim._hullfield_gpu_raster import (  # noqa: PLC0415
        build_gpu_field_batch,
        shell_field_hits_from_gpu_batch,
    )

    # Combine: 5 stacked walkable floors (triggers > LAYERS overflow patching from VRAM),
    # thin partition wall (< CELL=8), player-clip solid-from-top box, and upright displacement sheet.
    base_mesh = _box_mesh(
        [
            ((-96.0, -64.0, -16.0), (96.0, 64.0, 0.0)),  # floor 0
            ((-48.0, -48.0, 48.0), (48.0, 48.0, 56.0)),  # floor 1
            ((-48.0, -48.0, 104.0), (48.0, 48.0, 112.0)),  # floor 2
            ((-48.0, -48.0, 160.0), (48.0, 48.0, 168.0)),  # floor 3
            ((-48.0, -48.0, 216.0), (48.0, 48.0, 224.0)),  # floor 4 (5th layer -> overflow!)
            ((60.0, -48.0, 0.0), (63.0, 48.0, 120.0)),  # thin wall (3u < CELL=8)
            ((-96.0, 32.0, -16.0), (-64.0, 64.0, 320.0)),  # tall clip solid rising above z_span
        ],
        clip_mask=[False, False, False, False, False, False, True],
    )
    # Append an upright displacement sheet wall.
    sheet_v = np.array(
        [
            [-20.0, -64.0, 0.0],
            [-20.0, -32.0, 0.0],
            [-20.0, -32.0, 96.0],
            [-20.0, -64.0, 96.0],
        ],
        dtype=np.float64,
    )
    n_v = len(base_mesh.vertices)
    sheet_f = np.array([[n_v, n_v + 1, n_v + 2], [n_v, n_v + 2, n_v + 3]], dtype=np.int64)
    mesh = CollisionMesh(
        np.concatenate([base_mesh.vertices, sheet_v], axis=0),
        np.concatenate([base_mesh.faces, sheet_f], axis=0),
        clip_faces=np.concatenate([base_mesh.clip_faces, np.zeros(2, dtype=np.bool_)]),
        sheet_faces=np.concatenate([np.zeros(len(base_mesh.faces), dtype=np.bool_), np.ones(2, dtype=np.bool_)]),
    )
    tris = hullfield.mesh_triangles(mesh)
    requests = [
        (np.array([-96.0, -64.0, 96.0, 64.0], dtype=np.float64), (-32.0, 260.0)),
        (np.array([200.0, 200.0, 240.0, 240.0], dtype=np.float64), (-32.0, 260.0)),  # empty air box
    ]

    # CPU reference.
    cpu_parts = hullfield.field_hits_many(tris, requests)
    cpu_fields = [_field_from_hits_one(p) for p in cpu_parts]

    # Full-VRAM pipeline with interpret=True on CPU (zero GPU->CPU hit/thin-wall copies).
    gpu_batch = build_gpu_field_batch(tris, requests, hfb.CELL, interpret=True)
    assert gpu_batch is not None
    assert ("nw", float(hfb.CELL), True) in tris._gpu_cache
    assert ("upright_faces", True) in tris._gpu_cache
    assert ("upright_sheets", float(hfb.CELL), True) in tris._gpu_cache
    cached_nw = tris._gpu_cache[("nw", float(hfb.CELL), True)]

    shells = shell_field_hits_from_gpu_batch(gpu_batch)
    assert all(len(s.rays) == 0 for s in shells)  # confirms zero CPU hit materialization!
    gpu_grids = fill_fields_batch_gpu_device(shells, interpret=True)

    # Second call reuses the exact same static mesh cache object.
    _ = build_gpu_field_batch(tris, requests, hfb.CELL, interpret=True)
    assert tris._gpu_cache[("nw", float(hfb.CELL), True)] is cached_nw

    for cpu_f, (fl_d, fr_d, orig) in zip(cpu_fields, gpu_grids, strict=True):
        assert isinstance(fl_d, jax.Array)
        assert isinstance(fr_d, jax.Array)
        fl_np, fr_np = np.asarray(fl_d), np.asarray(fr_d)
        np.testing.assert_array_equal(np.isfinite(fl_np), np.isfinite(cpu_f.floors))
        np.testing.assert_array_equal(np.isposinf(fl_np), np.isposinf(cpu_f.floors))
        np.testing.assert_allclose(fl_np, cpu_f.floors, atol=2e-4, rtol=0.0)
        np.testing.assert_allclose(fr_np, cpu_f.free, atol=2e-4, rtol=0.0)
        np.testing.assert_array_equal(orig, cpu_f.origin)


def test_pallas_any_hit_visible_many_matches_xla_and_embree() -> None:
    """Fused Pallas-Triton any-hit BVH kernel (`_trace_any_hit_pallas`) matches XLA and Embree."""
    mesh = _box_mesh(
        [
            ((-100.0, -64.0, -16.0), (100.0, 64.0, 0.0)),
            ((-10.0, -40.0, 0.0), (10.0, 40.0, 96.0)),
            ((40.0, -64.0, 0.0), (52.0, 10.0, 128.0)),
            ((-60.0, 16.0, 32.0), (-24.0, 64.0, 80.0)),
        ]
    )
    rng = np.random.default_rng(2026)
    n_rays = 150  # non-power-of-two to exercise tail `n_active` masking
    starts = np.column_stack(
        [rng.uniform(-90.0, 90.0, n_rays), rng.uniform(-50.0, 50.0, n_rays), rng.uniform(5.0, 120.0, n_rays)]
    )
    ends = np.column_stack(
        [rng.uniform(-90.0, 90.0, n_rays), rng.uniform(-50.0, 50.0, n_rays), rng.uniform(5.0, 120.0, n_rays)]
    )
    segments = np.stack([starts, ends], axis=1)

    intersector = JaxRayIntersector(mesh.vertices, mesh._sight_faces)
    pallas_vis = intersector.visible_many(segments, chunk_size=128, use_pallas=True, interpret=True)
    xla_vis = intersector.visible_many(segments, chunk_size=128, use_pallas=False)
    embree_vis = mesh._clear_many(segments, mesh._intersector)

    np.testing.assert_array_equal(pallas_vis, xla_vis)
    np.testing.assert_array_equal(pallas_vis, embree_vis)


def test_gpu_floor_below_and_walkable_many_match_cpu_embree(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPU BVH `floor_below` and `walkable_many` match CPU Embree on sloped floors, clip, and no-floor faces."""
    verts = np.array(
        [
            # Flat floor at z=0
            [-100.0, -100.0, 0.0],
            [100.0, -100.0, 0.0],
            [100.0, 100.0, 0.0],
            [-100.0, 100.0, 0.0],
            # Sloped ramp from z=10 at x=-40 to z=40 at x=40
            [-40.0, -40.0, 10.0],
            [40.0, -40.0, 40.0],
            [40.0, 40.0, 40.0],
            [-40.0, 40.0, 10.0],
            # Clip wall at x=0, z=40..120
            [0.0, -80.0, 40.0],
            [0.0, 80.0, 40.0],
            [0.0, 80.0, 120.0],
            [0.0, -80.0, 120.0],
            # No-floor sheet above everything at z=80 (must be skipped by floor_below/walkable)
            [-100.0, -100.0, 80.0],
            [100.0, -100.0, 80.0],
            [100.0, 100.0, 80.0],
            [-100.0, 100.0, 80.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [8, 9, 10],
            [8, 10, 11],
            [12, 13, 14],
            [12, 14, 15],
        ],
        dtype=np.int64,
    )
    clip = np.array([False, False, False, False, True, True, False, False])
    no_floor = np.array([False, False, False, False, False, False, True, True])
    mesh = CollisionMesh(verts, faces, clip_faces=clip, no_floor_faces=no_floor)

    rng = np.random.default_rng(77)
    pts = np.column_stack(
        [rng.uniform(-120.0, 120.0, 200), rng.uniform(-120.0, 120.0, 200), rng.uniform(50.0, 100.0, 200)]
    )
    segs = np.stack(
        [
            np.column_stack(
                [rng.uniform(-80.0, 80.0, 100), rng.uniform(-80.0, 80.0, 100), rng.uniform(50.0, 100.0, 100)]
            ),
            np.column_stack(
                [rng.uniform(-80.0, 80.0, 100), rng.uniform(-80.0, 80.0, 100), rng.uniform(50.0, 100.0, 100)]
            ),
        ],
        axis=1,
    )

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "0")
    cpu_floors = mesh.floor_below(pts)
    cpu_walk = mesh.walkable_many(segs)

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "1")
    gpu_floors = mesh.floor_below(pts)
    gpu_walk = mesh.walkable_many(segs)

    np.testing.assert_array_equal(np.isnan(gpu_floors), np.isnan(cpu_floors))
    finite = np.isfinite(cpu_floors)
    np.testing.assert_allclose(gpu_floors[finite], cpu_floors[finite], atol=1e-9, rtol=0.0)
    np.testing.assert_array_equal(gpu_walk, cpu_walk)


def test_lighting_and_snap_to_ground_gpu_match_cpu_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Single-batch `area_lighting` and `snap_to_ground` produce identical results on CPU and GPU raytrace."""
    from pathlib import Path  # noqa: PLC0415

    from srctools.bsp import BSP as ReadBsp  # noqa: PLC0415

    from mapgen.geometry.collision import load_collision_mesh  # noqa: PLC0415
    from mapgen.model.nav import read_nav  # noqa: PLC0415
    from mapgen.model.navgraph import area_center  # noqa: PLC0415
    from mapgen.sim.ground import snap_to_ground  # noqa: PLC0415
    from mapgen.sim.lighting import area_lighting  # noqa: PLC0415
    from mapgen.sim.map import SimArea, SimMap, visibility_matrix  # noqa: PLC0415

    bsp_path = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    bsp = ReadBsp(bsp_path)
    nav = read_nav(bsp_path.with_suffix(".nav").read_bytes())
    mesh = load_collision_mesh(bsp_path, player_clip=True, bsp=bsp)
    areas = tuple(
        SimArea(a.id, area_center(a), a.attributes, a.corners, None) for a in sorted(nav.areas, key=lambda a: a.id)
    )
    sim = SimMap("fixture_checkpoint", None, areas, (), visibility_matrix([a.id for a in areas], {}), ())
    eyes = [(a.center[0], a.center[1], a.center[2] + 64.0) for a in areas]

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "0")
    cpu_levels, cpu_glare = area_lighting(bsp, mesh, eyes)
    cpu_snap, cpu_report = snap_to_ground(sim, mesh)

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "1")
    gpu_levels, gpu_glare = area_lighting(bsp, mesh, eyes)
    gpu_snap, gpu_report = snap_to_ground(sim, mesh)

    assert gpu_levels == cpu_levels
    assert gpu_glare == cpu_glare
    assert gpu_snap.areas == cpu_snap.areas
    assert gpu_report == cpu_report


def test_cached_prop_solid_hull_and_axis_brush_box_match_reference() -> None:
    """Cached model-space prop ConvexHull transform and axis-box `_brush_box` match exact references."""
    from scipy.spatial import ConvexHull  # noqa: PLC0415
    from srctools.bsp import StaticProp  # noqa: PLC0415
    from srctools.math import Angle, Vec  # noqa: PLC0415

    from mapgen.geometry.collision import (  # noqa: PLC0415
        BrushPlanes,
        _brush_box,
        _place_prop_solid,
        _prop_piece_hull,
        place_prop,
    )
    from mapgen.geometry.phy import ConvexPiece  # noqa: PLC0415

    # 1. Axis-aligned 6-plane brush box fast path vs exact half-space bounds.
    normals = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    dists = np.array([120.0, 40.0, 80.0, -10.0, 64.0, 16.0], dtype=np.float64)
    box = _brush_box(BrushPlanes(normals, dists, np.ones(6, dtype=np.bool_)))
    assert box is not None
    np.testing.assert_allclose(box[0], [-40.0, 10.0, -16.0], atol=1e-12)
    np.testing.assert_allclose(box[1], [120.0, 80.0, 64.0], atol=1e-12)

    # 2. Cached model-space prop ConvexHull vs direct world-space ConvexHull on rotated/scaled prop.
    rng = np.random.default_rng(99)
    pts = rng.uniform(-20.0, 20.0, size=(16, 3))
    hull = ConvexHull(pts)
    piece = ConvexPiece(pts, np.asarray(hull.simplices, dtype=np.int64))
    hull_data = _prop_piece_hull(piece)
    assert hull_data is not None

    prop = StaticProp("models/test.mdl", Vec(150.0, -80.0, 32.0), Angle(15.0, 47.0, -10.0), solidity=6, scaling=1.75)
    fast_solid = _place_prop_solid(prop, hull_data, piece)
    assert fast_solid is not None

    placed = place_prop(prop, piece.points[np.unique(piece.triangles)])
    ref_eq = np.unique(ConvexHull(placed).equations.round(9), axis=0)
    ref_lo, ref_hi = placed.min(axis=0), placed.max(axis=0)
    np.testing.assert_allclose(fast_solid.low, ref_lo, atol=1e-9)
    np.testing.assert_allclose(fast_solid.high, ref_hi, atol=1e-9)
    # Test 500 random points in/around the prop AABB: half-space membership must agree identically.
    probe = rng.uniform(ref_lo - 5.0, ref_hi + 5.0, size=(500, 3))
    in_fast = (probe @ fast_solid.normals.T <= fast_solid.dists + 1e-6).all(axis=1)
    in_ref = (probe @ ref_eq[:, :3].T <= -ref_eq[:, 3] + 1e-6).all(axis=1)
    np.testing.assert_array_equal(in_fast, in_ref)


def test_box_walks_with_tri_bounds_matches_reference() -> None:
    """`box_walks` with precomputed `tri_bounds` and prepared local triangles matches unindexed reference."""
    from mapgen.sim.boxwalk import box_walks  # noqa: PLC0415

    mesh = _box_mesh(
        [
            ((-120.0, -64.0, -16.0), (120.0, 64.0, 0.0)),
            ((0.0, -64.0, 0.0), (8.0, -18.0, 128.0)),
            ((0.0, 18.0, 0.0), (8.0, 64.0, 128.0)),
        ]
    )
    tris = hullfield.mesh_triangles(mesh)
    src = np.array([[-90.0, -20.0, 0.0], [-50.0, -20.0, 0.0], [-50.0, 20.0, 0.0], [-90.0, 20.0, 0.0]], dtype=np.float64)
    dst = np.array([[50.0, -20.0, 0.0], [90.0, -20.0, 0.0], [90.0, 20.0, 0.0], [50.0, 20.0, 0.0]], dtype=np.float64)
    assert box_walks(tris.tri, src, dst, tri_bounds=(tris.lo, tris.hi)) == box_walks(tris.tri, src, dst)


def test_gpu_chunk_ceilings_and_ladders_capped_at_one_million() -> None:
    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    assert hfg._MAX_BATCH_HITS == 1 << 20
    assert hfg._MAX_GPU_RASTER_PAIRS == 1 << 20
    assert hfgr._MAX_GPU_THIN_CUTS == 1 << 20
    assert hfgr._MAX_GPU_SHEET_PAIRS == 1 << 20

    assert max(h for h, _ in hfg._SCAN_LADDER) == 1 << 20
    assert max(p for _, p in hfg._RASTER_LADDER) == 1 << 20
    assert max(c for _, c in hfgr._THIN_CUT_LADDER) == 1 << 20
    assert max(hfgr._THIN_PAIR_LADDER) == 1 << 20
    assert max(p for _, p in hfgr._SHEET_PAIR_LADDER) == 1 << 20

    # Intermediate 524,288 rung avoids jumping 300k straight to 1,048,576 while keeping ladders compact.
    assert hfg._select_coupled_caps(300_000, 300_000, hfg._SCAN_LADDER) == (524288, 524288)
    assert hfg._select_coupled_caps(80_000, 300_000, hfg._RASTER_LADDER) == (131072, 524288)
    assert hfg._select_coupled_caps(80_000, 300_000, hfgr._THIN_CUT_LADDER) == (131072, 524288)
    assert hfgr._select_1d_cap(300_000, hfgr._THIN_PAIR_LADDER) == 524288
    assert hfg._select_coupled_caps(80_000, 300_000, hfgr._SHEET_PAIR_LADDER) == (131072, 524288)


def test_gpu_vram_pipeline_zero_recompiles_across_varying_batch_counts() -> None:
    """Varying box/hit/thin/cell counts within a ladder rung must trigger zero new JAX compilations after warmup."""
    import jax._src.monitoring as jax_mon  # noqa: PLC0415

    from mapgen.sim._hullfield_gpu import fill_fields_batch_gpu_device as _orig_fill  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import build_gpu_field_batch as _orig_build  # noqa: PLC0415

    # Multi-feature mesh: 5 stacked floors (overflow patch), thin wall, upright sheet, and tall clip solid.
    base_mesh = _box_mesh(
        [
            ((-220.0, -220.0, -16.0), (220.0, 220.0, 0.0)),
            ((-120.0, -120.0, 48.0), (120.0, 120.0, 56.0)),
            ((-120.0, -120.0, 104.0), (120.0, 120.0, 112.0)),
            ((-120.0, -120.0, 160.0), (120.0, 120.0, 168.0)),
            ((-120.0, -120.0, 216.0), (120.0, 120.0, 224.0)),
            ((60.0, -140.0, 0.0), (63.0, 140.0, 120.0)),
            ((-200.0, 120.0, -16.0), (-120.0, 200.0, 320.0)),
        ],
        clip_mask=[False, False, False, False, False, False, True],
    )
    sheet_v = np.array(
        [
            [-20.0, -140.0, 0.0],
            [-20.0, 140.0, 0.0],
            [-20.0, 140.0, 96.0],
            [-20.0, -140.0, 96.0],
        ],
        dtype=np.float64,
    )
    n_v = len(base_mesh.vertices)
    sheet_f = np.array([[n_v, n_v + 1, n_v + 2], [n_v, n_v + 2, n_v + 3]], dtype=np.int64)
    mesh = CollisionMesh(
        np.concatenate([base_mesh.vertices, sheet_v], axis=0),
        np.concatenate([base_mesh.faces, sheet_f], axis=0),
        clip_faces=np.concatenate([base_mesh.clip_faces, np.zeros(2, dtype=np.bool_)]),
        sheet_faces=np.concatenate([np.zeros(len(base_mesh.faces), dtype=np.bool_), np.ones(2, dtype=np.bool_)]),
    )
    tris = hullfield.mesh_triangles(mesh)

    def _box(x0: float, y0: float) -> tuple[np.ndarray, tuple[float, float]]:
        return (np.array([x0, y0, x0 + 176.0, y0 + 176.0], dtype=np.float64), (-32.0, 260.0))

    # 5 batches with 1, 5, 4, 6, 7 boxes at distinct positions -> 5 distinct hit, thin-wall, upright, and cell counts.
    # Batch 0 warms b_pad=1; Batch 1 warms b_pad=16, g_ray=65536, cells_pad=4096; Batches 2, 3, 4 must compile 0 times!
    batches = [
        [_box(-200.0, -200.0)],
        [
            _box(-200.0, 32.0),
            _box(-160.0, -160.0),
            _box(-96.0, -48.0),
            _box(-32.0, -136.0),
            _box(0.0, -32.0),
        ],
        [
            _box(-192.0, -16.0),
            _box(-112.0, -128.0),
            _box(-64.0, -64.0),
            _box(-24.0, -96.0),
        ],
        [
            _box(-200.0, 24.0),
            _box(-168.0, -152.0),
            _box(-120.0, -72.0),
            _box(-72.0, -152.0),
            _box(-40.0, -24.0),
            _box(-8.0, -104.0),
        ],
        [
            _box(-200.0, 40.0),
            _box(-176.0, -144.0),
            _box(-128.0, -80.0),
            _box(-80.0, -160.0),
            _box(-48.0, -16.0),
            _box(-16.0, -112.0),
            _box(8.0, -48.0),
        ],
    ]

    compile_events: list[str] = []

    def _listener(event: str, **_kw: object) -> None:
        if "compil" in event:
            compile_events.append(event)

    jax_mon.register_event_listener(_listener)
    try:
        deltas: list[int] = []
        hit_counts: list[int] = []
        last_grids: list[tuple[object, object, np.ndarray]] = []
        with (
            mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=True),
            mock.patch("mapgen.sim.hullfield.gpu_hullfield_available", return_value=True),
            mock.patch(
                "mapgen.sim._hullfield_gpu_raster.build_gpu_field_batch",
                side_effect=lambda *args, **kwargs: _orig_build(*args, **kwargs, interpret=True),
            ),
            mock.patch(
                "mapgen.sim.hullfield.fill_fields_batch_gpu_device",
                side_effect=lambda *args, **kwargs: _orig_fill(*args, **kwargs, interpret=True),
            ),
        ):
            for reqs in batches:
                before = len(compile_events)
                parts = hullfield.field_hits_many(tris, reqs, device_resident=True)
                batch_obj = parts[0]._gpu_batch
                assert batch_obj is not None
                hit_counts.append(batch_obj.n_hits)
                grids = hullfield.device_grids_from_hits(parts)
                for fl_d, fr_d, _ in grids:
                    fl_d.block_until_ready()
                    fr_d.block_until_ready()
                deltas.append(len(compile_events) - before)
                last_grids = grids
    finally:
        jax_mon.unregister_event_listener(_listener)

    # Confirm the batches actually had distinct dynamic hit counts.
    assert len(set(hit_counts)) == len(batches), f"Expected 5 distinct hit counts, got {hit_counts}"
    # After batch 0 (b_pad=1) and batch 1 (b_pad=16) warmup, batches 2, 3, 4 must trigger ZERO new JAX compilations.
    assert deltas[2:] == [0, 0, 0], f"Unexpected JAX recompilations on post-warmup batches: {deltas}"

    # Verify numerical parity on the 7-box batch against CPU.
    cpu_parts = hullfield.field_hits_many(tris, batches[-1])
    cpu_fields = [_field_from_hits_one(p) for p in cpu_parts]
    for cpu_f, (fl_d, fr_d, orig) in zip(cpu_fields, last_grids, strict=True):
        fl_np, fr_np = np.asarray(fl_d), np.asarray(fr_d)
        np.testing.assert_array_equal(np.isfinite(fl_np), np.isfinite(cpu_f.floors))
        np.testing.assert_array_equal(np.isposinf(fl_np), np.isposinf(cpu_f.floors))
        np.testing.assert_allclose(fl_np, cpu_f.floors, atol=2e-4, rtol=0.0)
        np.testing.assert_allclose(fr_np, cpu_f.free, atol=2e-4, rtol=0.0)
        np.testing.assert_array_equal(orig, cpu_f.origin)


def test_grids_for_requests_and_mover_passes_zero_recompiles_varying_tile_shapes() -> None:
    """`_grids_for_requests` + `mover_passes_jobs` must trigger 0 new compiles across unique `(nx, ny)` tile shapes."""
    import jax._src.monitoring as jax_mon  # noqa: PLC0415

    from mapgen.sim._hullfield_gpu import fill_fields_batch_gpu_device as _orig_fill  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import build_gpu_field_batch as _orig_build  # noqa: PLC0415

    mesh = _box_mesh(
        [
            ((-220.0, -220.0, -16.0), (220.0, 220.0, 0.0)),
            ((60.0, -140.0, 0.0), (63.0, 140.0, 120.0)),
            ((-200.0, 120.0, -16.0), (-120.0, 200.0, 240.0)),
        ],
        clip_mask=[False, False, True],
    )
    tris = hullfield.mesh_triangles(mesh)

    def _req(x0: float, y0: float, w: float, h: float) -> tuple[np.ndarray, tuple[float, float]]:
        return (np.array([x0, y0, x0 + w, y0 + h], dtype=np.float64), (-32.0, 200.0))

    # Every box across all batches has a distinct unpadded (nx, ny) within _GRID_BUCKET (256).
    # Batch 0 (3 boxes -> count=4 stack) warms count=4 & (256, 256) extraction;
    # Batch 1 (5 boxes -> count=8 stack) warms count=8 stack;
    # Batches 2 (4 boxes -> count=4), 3 (6 boxes -> count=8), 4 (7 boxes -> count=8) must trigger 0 new compiles!
    batches = [
        [
            _req(-160.0, -160.0, 112.0, 152.0),
            _req(-144.0, -120.0, 168.0, 104.0),
            _req(-128.0, -144.0, 136.0, 184.0),
        ],
        [
            _req(-176.0, -168.0, 104.0, 144.0),
            _req(-152.0, -136.0, 160.0, 112.0),
            _req(-120.0, -152.0, 128.0, 168.0),
            _req(-96.0, -112.0, 144.0, 120.0),
            _req(-184.0, -88.0, 120.0, 136.0),
        ],
        [
            _req(-168.0, -152.0, 96.0, 160.0),
            _req(-136.0, -128.0, 176.0, 96.0),
            _req(-112.0, -160.0, 152.0, 144.0),
            _req(-144.0, -104.0, 128.0, 128.0),
        ],
        [
            _req(-160.0, -144.0, 88.0, 168.0),
            _req(-128.0, -112.0, 184.0, 88.0),
            _req(-152.0, -168.0, 144.0, 152.0),
            _req(-104.0, -136.0, 112.0, 136.0),
            _req(-176.0, -96.0, 136.0, 112.0),
            _req(-120.0, -88.0, 152.0, 104.0),
        ],
        [
            _req(-168.0, -136.0, 104.0, 176.0),
            _req(-144.0, -160.0, 168.0, 96.0),
            _req(-112.0, -120.0, 120.0, 160.0),
            _req(-160.0, -104.0, 152.0, 120.0),
            _req(-128.0, -152.0, 136.0, 136.0),
            _req(-96.0, -144.0, 112.0, 128.0),
            _req(-184.0, -128.0, 128.0, 112.0),
        ],
    ]
    # Confirm unpadded (nx, ny) shapes actually vary widely across batches.
    all_shapes = {hfb._grid(box, hfb.CELL)[1:] for reqs in batches for box, _ in reqs}
    assert len(all_shapes) >= 15

    starts = np.array([[-64.0, -32.0, 0.0], [-48.0, 16.0, 0.0]], dtype=np.float32)
    ends = np.array([[16.0, -32.0, 0.0], [16.0, 16.0, 0.0]], dtype=np.float32)

    compile_events: list[str] = []

    def _listener(event: str, **_kw: object) -> None:
        if "compil" in event:
            compile_events.append(event)

    jax_mon.register_event_listener(_listener)
    try:
        deltas: list[int] = []
        last_passes: list[np.ndarray] = []
        with (
            mock.patch.object(hullroutes.jax, "default_backend", return_value="gpu"),
            mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=True),
            mock.patch("mapgen.sim.hullfield.gpu_hullfield_available", return_value=True),
            mock.patch(
                "mapgen.sim._hullfield_gpu_raster.build_gpu_field_batch",
                side_effect=lambda *args, **kwargs: _orig_build(*args, **kwargs, interpret=True),
            ),
            mock.patch(
                "mapgen.sim.hullfield.fill_fields_batch_gpu_device",
                side_effect=lambda *args, **kwargs: _orig_fill(*args, **kwargs, interpret=True),
            ),
        ):
            for reqs in batches:
                before = len(compile_events)
                grids = hullroutes._grids_for_requests(tris, reqs)
                first_fl = grids[0][0]
                for g in grids:
                    assert len(g) == 6
                    fl_d, fr_d, _, _, _, _ = g
                    assert fl_d is first_fl
                    assert fl_d.ndim == 2
                    assert fl_d.shape[1] == LAYERS
                    assert fr_d.shape == fl_d.shape
                jobs = [(g, starts, ends, 16.0) for g in grids]
                last_passes = hullroutes.mover_passes_jobs(jobs, step=16.0)
                deltas.append(len(compile_events) - before)
    finally:
        jax_mon.unregister_event_listener(_listener)

    assert deltas[2:] == [0, 0, 0], f"Unexpected JAX recompilations across varying tile shapes: {deltas}"

    # Verify mover_passes_jobs parity against CPU grids on the 7-box batch.
    cpu_parts = hullfield.field_hits_many(tris, batches[-1])
    cpu_fields = [_field_from_hits_one(p) for p in cpu_parts]
    cpu_passes = hullroutes.mover_passes_jobs(
        [((f.floors, f.free, f.origin), starts, ends, 16.0) for f in cpu_fields], step=16.0
    )
    for got, exp in zip(last_passes, cpu_passes, strict=True):
        np.testing.assert_array_equal(got, exp)


def test_solid_stretches_batch_gpu_matches_cpu_exact() -> None:
    """`solid_stretches_batch_gpu` must match CPU `solid_stretches` bit-for-bit across varied hit patterns."""
    from mapgen.sim._hullfield_gpu import solid_stretches_batch_gpu  # noqa: PLC0415

    crossing = np.array([1, -1, 0], dtype=np.int64)
    walkable = np.array([True, False, True], dtype=np.bool_)

    # Item 0: overlapping solids, shared-edge repeat, and a solid extending down to `bottom`.
    hits_0 = FieldHits(
        np.array([0.0, 0.0], dtype=np.float32),
        2,
        2,
        np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3], dtype=np.int64),
        np.array([0, 0, 1, 1, 0, 0, 1, 0, 1, 0], dtype=np.int64),
        np.array([100.0, 80.0, 60.0, 20.0, 50.0, 50.0, 10.0, 40.0, 40.0, 120.0], dtype=np.float64),
        crossing,
        walkable,
        inner=np.array([True, True, True, True, False, False, True, True, True, True], dtype=np.bool_),
    )
    mask_0 = np.array([True, True, True, True], dtype=np.bool_)

    # Item 1: empty hits.
    hits_1 = FieldHits(
        np.array([16.0, 16.0], dtype=np.float32),
        2,
        2,
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.float64),
        crossing,
        walkable,
    )

    # Item 2: filtered with `only_rays` mask and negative heights.
    hits_2 = FieldHits(
        np.array([-32.0, -32.0], dtype=np.float32),
        2,
        2,
        np.array([0, 0, 1, 1, 2, 2, 3], dtype=np.int64),
        np.array([0, 1, 0, 1, 0, 1, 0], dtype=np.int64),
        np.array([-10.25, -50.5, 30.0, -5.0, 15.0, 5.0, -2.0], dtype=np.float64),
        crossing,
        walkable,
    )
    mask_2 = np.array([True, False, True, True], dtype=np.bool_)

    items = [(hits_0, -100.0, mask_0), (hits_1, -100.0, None), (hits_2, -200.0, mask_2)]
    cpu_out = [hfb.solid_stretches(h, b, only_rays=m) for h, b, m in items]
    gpu_out = solid_stretches_batch_gpu(items, interpret=True)

    for (c_r, c_t, c_l), (g_r, g_t, g_l) in zip(cpu_out, gpu_out, strict=True):
        np.testing.assert_array_equal(g_r, c_r)
        np.testing.assert_array_equal(g_t, c_t)
        np.testing.assert_array_equal(g_l, c_l)


def test_depths_batch_gpu_matches_cpu_exact() -> None:
    """`depths_batch_gpu` must match CPU `_depths` bit-for-bit with and without `start` and `need_extra`."""
    from mapgen.sim._hullfield_gpu import depths_batch_gpu  # noqa: PLC0415

    crossing = np.array([1, -1, 0], dtype=np.int64)
    walkable = np.array([True, False, True], dtype=np.bool_)
    hits_0 = FieldHits(
        np.array([0.0, 0.0], dtype=np.float32),
        2,
        2,
        np.array([0, 0, 0, 1, 1, 1, 2, 3], dtype=np.int64),
        np.array([1, 0, 1, 0, 0, 1, 1, 0], dtype=np.int64),
        np.array([100.0, 80.0, 20.0, 50.0, 50.0, 10.0, 40.0, 120.0], dtype=np.float64),
        crossing,
        walkable,
        inner=np.array([True, True, True, False, False, True, True, True], dtype=np.bool_),
    )
    hits_1 = FieldHits(
        np.array([16.0, 16.0], dtype=np.float32),
        2,
        2,
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.float64),
        crossing,
        walkable,
    )
    start_0 = np.array([1, 0, 0, 2], dtype=np.int64)
    items = [
        (hits_0, np.arange(len(hits_0.rays), dtype=np.int64), start_0),
        (hits_1, np.zeros(0, dtype=np.int64), None),
        (hits_0, np.array([0, 2, 3, 5, 6], dtype=np.int64), None),
    ]
    cpu_out = [hfb._depths(h, s, st) for h, s, st in items]
    gpu_out_full = depths_batch_gpu(items, need_extra=True, interpret=True)
    gpu_out_no_extra = depths_batch_gpu(items, need_extra=False, interpret=True)

    for (cr, cz, cd, ce), (gr, gz, gd, ge), (nr, nz, nd, _) in zip(
        cpu_out, gpu_out_full, gpu_out_no_extra, strict=True
    ):
        np.testing.assert_array_equal(gr, cr)
        np.testing.assert_array_equal(gz, cz)
        np.testing.assert_array_equal(gd, cd)
        np.testing.assert_array_equal(ge, ce)
        np.testing.assert_array_equal(nr, cr)
        np.testing.assert_array_equal(nz, cz)
        np.testing.assert_array_equal(nd, cd)


def _open_bottom_test_scene() -> tuple[CollisionMesh, tuple[list[object], list[object]]]:
    """Synthetic mesh with closed brushes, a clip box, an upright sheet, and an open-bottom brush."""
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    from mapgen.geometry.collision import Solid  # noqa: PLC0415

    def _solid_box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Solid:
        pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float64)
        eq = ConvexHull(pts).equations
        return Solid(eq[:, :3], -eq[:, 3], np.array(lo, np.float64), np.array(hi, np.float64))

    closed_bounds = [
        ((-160.0, -160.0, -16.0), (160.0, 160.0, 0.0)),
        ((-80.0, -80.0, 0.0), (-32.0, -32.0, 96.0)),
        ((48.0, 32.0, 0.0), (96.0, 80.0, 128.0)),
    ]
    base_mesh = _box_mesh(closed_bounds, clip_mask=[False, False, True])
    open_box = _box_mesh([((16.0, -96.0, 48.0), (80.0, -32.0, 96.0))])
    open_tris = open_box.vertices[open_box.faces]
    open_normals = np.cross(open_tris[:, 1] - open_tris[:, 0], open_tris[:, 2] - open_tris[:, 0])
    open_faces = open_box.faces[open_normals[:, 2] >= -1e-6] + len(base_mesh.vertices)

    sheet_v = np.array(
        [[-16.0, -120.0, 0.0], [-16.0, 120.0, 0.0], [-16.0, 120.0, 64.0], [-16.0, -120.0, 64.0]],
        dtype=np.float64,
    )
    sb = len(base_mesh.vertices) + len(open_box.vertices)
    sheet_faces = np.array([[sb, sb + 1, sb + 2], [sb, sb + 2, sb + 3]], dtype=np.int64)

    verts = np.concatenate([base_mesh.vertices, open_box.vertices, sheet_v], axis=0)
    faces = np.concatenate([base_mesh.faces, open_faces, sheet_faces], axis=0)
    clip_faces = np.concatenate(
        [base_mesh.clip_faces, np.zeros(len(open_faces), np.bool_), np.zeros(len(sheet_faces), np.bool_)]
    )
    sheet_mask = np.concatenate(
        [np.zeros(len(base_mesh.faces) + len(open_faces), np.bool_), np.ones(len(sheet_faces), np.bool_)]
    )
    mesh = CollisionMesh(verts, faces, clip_faces=clip_faces, sheet_faces=sheet_mask)
    view_solids: list[object] = [
        _solid_box(*closed_bounds[0]),
        _solid_box(*closed_bounds[1]),
        _solid_box((16.0, -96.0, 48.0), (80.0, -32.0, 96.0)),
    ]
    clip_solids: list[object] = [_solid_box(*closed_bounds[2])]
    return mesh, (view_solids, clip_solids)


def test_gpu_opening_cells_and_unended_columns_match_cpu_exact() -> None:
    """GPU-batched `opening_cells_with_parts` and `unended_columns` match CPU 0-diff and skip `_thin_walls`."""
    from typing import Any  # noqa: PLC0415

    from mapgen.geometry.collision import openings_among  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu import depths_batch_gpu as _orig_depths_batch  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu import solid_stretches_batch_gpu as _orig_stretches  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import tile_hits_many_gpu as _orig_tile_gpu  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import upright_walls_batch_gpu as _orig_uw_gpu  # noqa: PLC0415

    mesh, (view_solids, clip_solids) = _open_bottom_test_scene()
    solids: Any = (view_solids, clip_solids)
    box = np.array([-160.0, -160.0, 160.0, 160.0], dtype=np.float64)
    windows = [(-32.0, 160.0), (-32.0, 224.0)]

    # Use side=16 so box splits into 3x3 = 9 parts (> _GPU_PART_BATCH=8, exercising multi-batch GPU chunking!).
    with mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=False):
        cpu_cells, cpu_active = hfb.opening_cells_with_parts(mesh, box, windows, solids, side=16)
        cpu_unended_before = hfb.unended_columns(mesh, box, windows, solids, side=16)

    assert len(cpu_cells) > 0, "Synthetic open-bottom brush must trigger opening cells"
    assert len(cpu_unended_before) > 0, "Synthetic open-bottom brush must have unended columns before openings"
    assert len(cpu_active) > hfb._GPU_PART_BATCH

    depths_batch_calls = 0

    def _wrapped_depths_batch(*a: Any, **kw: Any) -> Any:
        nonlocal depths_batch_calls
        depths_batch_calls += 1
        return _orig_depths_batch(*a, **{**kw, "interpret": True})

    with (
        mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=True),
        mock.patch(
            "mapgen.sim._hullfield_gpu_raster.tile_hits_many_gpu",
            side_effect=lambda *a, **kw: _orig_tile_gpu(*a, **{**kw, "interpret": True}),
        ),
        mock.patch(
            "mapgen.sim._hullfield_gpu_raster.upright_walls_batch_gpu",
            side_effect=lambda *a, **kw: _orig_uw_gpu(*a, **{**kw, "interpret": True}),
        ),
        mock.patch(
            "mapgen.sim._hullfield_gpu.solid_stretches_batch_gpu",
            side_effect=lambda *a, **kw: _orig_stretches(*a, **{**kw, "interpret": True}),
        ),
        mock.patch("mapgen.sim._hullfield_gpu.depths_batch_gpu", side_effect=_wrapped_depths_batch),
        mock.patch(
            "mapgen.sim._hullfield_gpu.depths_gpu",
            side_effect=AssertionError("single-item depths_gpu must not be called"),
        ),
        mock.patch.object(hfb, "_thin_walls", side_effect=AssertionError("_thin_walls must not be called")),
    ):
        gpu_cells, gpu_active = hfb.opening_cells_with_parts(mesh, box, windows, solids, side=16)
        gpu_unended_before = hfb.unended_columns(mesh, box, windows, solids, side=16)

        np.testing.assert_array_equal(gpu_cells, cpu_cells)
        assert gpu_active == cpu_active
        np.testing.assert_array_equal(gpu_unended_before, cpu_unended_before)

        # Apply openings and confirm GPU unended_columns clears to 0 using batched `depths_batch_gpu` (0 `depths_gpu`).
        mesh.openings = openings_among(solids[0], solids[1], gpu_cells)
        gpu_unended_after = hfb.unended_columns(
            mesh, box, windows, solids, side=16, active_parts=gpu_active, opening_cell_coords=gpu_cells
        )
        assert len(gpu_unended_after) == 0
        assert depths_batch_calls > 0


def test_gpu_opening_cells_part_cache_and_opening_cell_ray_filtering_exact() -> None:
    """`part_cache` skips `_prepare_gpu_part_batch` in `unended_columns` and matches unfiltered CPU 0-diff."""
    from typing import Any  # noqa: PLC0415

    from mapgen.geometry._openings_fast import SolidIndex  # noqa: PLC0415
    from mapgen.geometry.collision import openings_among  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu import depths_batch_gpu as _orig_depths_batch  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu import solid_stretches_batch_gpu as _orig_stretches  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import _unique_faces_lut  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import tile_hits_many_gpu as _orig_tile_gpu  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import upright_walls_batch_gpu as _orig_uw_gpu  # noqa: PLC0415

    # Verify `_unique_faces_lut` matches `np.unique(..., return_inverse=True)` on compact and sparse inputs.
    rng = np.random.default_rng(7)
    for fk in (
        rng.integers(100, 300, size=500, dtype=np.int64),
        np.array([5, 1_000_005, 5, 500_005], dtype=np.int64),
    ):
        u_lut, inv_lut = _unique_faces_lut(fk)
        u_ref, inv_ref = np.unique(fk, return_inverse=True)
        np.testing.assert_array_equal(u_lut, u_ref)
        np.testing.assert_array_equal(inv_lut, inv_ref)

    mesh, (view_solids, clip_solids) = _open_bottom_test_scene()
    solids: Any = (view_solids, clip_solids)
    indexed = (SolidIndex(solids[0]), SolidIndex(solids[1]))
    box = np.array([-160.0, -160.0, 160.0, 160.0], dtype=np.float64)
    windows = [(-32.0, 160.0), (-32.0, 224.0)]

    with mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=False):
        cpu_unended_before = hfb.unended_columns(mesh, box, windows, solids, side=16)

    prep_calls = 0
    _orig_prep = hfb._prepare_gpu_part_batch

    def _counting_prep(*a: Any, **kw: Any) -> Any:
        nonlocal prep_calls
        prep_calls += 1
        return _orig_prep(*a, **kw)

    with (
        mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=True),
        mock.patch(
            "mapgen.sim._hullfield_gpu_raster.tile_hits_many_gpu",
            side_effect=lambda *a, **kw: _orig_tile_gpu(*a, **{**kw, "interpret": True}),
        ),
        mock.patch(
            "mapgen.sim._hullfield_gpu_raster.upright_walls_batch_gpu",
            side_effect=lambda *a, **kw: _orig_uw_gpu(*a, **{**kw, "interpret": True}),
        ),
        mock.patch(
            "mapgen.sim._hullfield_gpu.solid_stretches_batch_gpu",
            side_effect=lambda *a, **kw: _orig_stretches(*a, **{**kw, "interpret": True}),
        ),
        mock.patch(
            "mapgen.sim._hullfield_gpu.depths_batch_gpu",
            side_effect=lambda *a, **kw: _orig_depths_batch(*a, **{**kw, "interpret": True}),
        ),
        mock.patch.object(hfb, "_prepare_gpu_part_batch", side_effect=_counting_prep),
    ):
        part_cache: dict[int, Any] = {}
        gpu_cells, gpu_active = hfb.opening_cells_with_parts(
            mesh, box, windows, solids, side=16, indexed_solids=indexed, part_cache=part_cache
        )
        assert len(part_cache) == len(gpu_active)
        prep_after_open = prep_calls
        assert prep_after_open > 0

        # 1. With NO openings attached yet, cached + ray-filtered `unended_columns` must still find the exact same
        #    unended columns as unfiltered CPU `unended_columns`, with ZERO new `_prepare_gpu_part_batch` calls!
        unended_before_cached = hfb.unended_columns(
            mesh,
            box,
            windows,
            solids,
            side=16,
            active_parts=gpu_active,
            opening_cell_coords=gpu_cells,
            indexed_solids=indexed,
            part_cache=dict(part_cache),
        )
        assert prep_calls == prep_after_open
        np.testing.assert_array_equal(unended_before_cached, cpu_unended_before)

        # 2. With openings attached, cached + ray-filtered `unended_columns` clears to 0 with ZERO re-rasterization
        #    and clears `part_cache` upon completion.
        mesh.openings = openings_among(solids[0], solids[1], gpu_cells, indexed=indexed)
        unended_after_cached = hfb.unended_columns(
            mesh,
            box,
            windows,
            solids,
            side=16,
            active_parts=gpu_active,
            opening_cell_coords=gpu_cells,
            indexed_solids=indexed,
            part_cache=part_cache,
        )
        assert prep_calls == prep_after_open
        assert len(unended_after_cached) == 0
        assert len(part_cache) == 0


def test_gpu_batch_solid_faces_and_borderline_recheck_zero_diff(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPU `solid_faces` and `_batch_solid_faces` match CPU Embree 0-diff (exact face indices + booleans).

    Covers: inside solid, touching solids, outside solid, grazing/on-face/corner points (borderline CPU re-check),
    clip box + clip-culling, large world offsets (>8000), zero-hit/empty queries, and both Pallas & XLA paths.
    """
    from mapgen.geometry.collision import _INSIDE_DIRECTIONS, _MOST_TOUCHING, _TOUCHING  # noqa: PLC0415
    from mapgen.sim.gpu_raytrace import PALLAS_INSIDE_BLOCK  # noqa: PLC0415

    assert PALLAS_INSIDE_BLOCK == 32
    ox, oy, oz = 8192.0, -4096.0, 1024.0
    mesh = _box_mesh(
        [
            ((ox + 0.0, oy + 0.0, oz + 0.0), (ox + 64.0, oy + 64.0, oz + 64.0)),
            ((ox + 64.0, oy + 0.0, oz + 0.0), (ox + 128.0, oy + 64.0, oz + 64.0)),
            ((ox + 0.0, oy + 96.0, oz + 0.0), (ox + 64.0, oy + 160.0, oz + 64.0)),
        ],
        clip_mask=[False, False, True],
    )
    rng = np.random.default_rng(2027)
    # Mix of interior, touching seam, outside, exact face/edge/corner grazing points, and far-away points.
    pts = np.vstack(
        [
            rng.uniform([ox - 32.0, oy - 32.0, oz - 16.0], [ox + 160.0, oy + 192.0, oz + 80.0], size=(256, 3)),
            np.array(
                [
                    [ox + 32.0, oy + 32.0, oz + 32.0],  # inside solid 1
                    [ox + 96.0, oy + 32.0, oz + 32.0],  # inside touching solid 2
                    [ox + 64.0, oy + 32.0, oz + 32.0],  # exactly on touching seam
                    [ox + 0.0, oy + 32.0, oz + 32.0],  # exactly on outer face (t=0)
                    [ox + 64.0, oy + 64.0, oz + 64.0],  # exact corner
                    [ox + 32.0, oy + 128.0, oz + 32.0],  # inside clip box
                    [ox + 32.0, oy + 96.0, oz + 32.0],  # on clip face
                    [ox - 500.0, oy - 500.0, oz - 500.0],  # far outside
                ],
                dtype=np.float64,
            ),
        ]
    )

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "0")
    cpu_solid, cpu_clip = mesh.solid_faces(pts)

    # Direct GPU solid_faces (with borderline CPU re-check) must match CPU Embree 0-diff on face indices too!
    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "1")
    gpu_solid, gpu_clip = mesh.solid_faces(pts)
    np.testing.assert_array_equal(gpu_solid, cpu_solid)
    np.testing.assert_array_equal(gpu_clip, cpu_clip)
    assert int((cpu_solid >= 0).sum()) > 0
    assert int((cpu_clip >= 0).sum()) > 0

    # Verify borderline mask flags the grazing / on-face points in both Pallas (interpret=True) and XLA paths.
    solid_idx = np.flatnonzero(~mesh.clip_faces & ~mesh.sheet_faces)
    solid_bvh = JaxRayIntersector(mesh.vertices, mesh.faces[solid_idx], face_ids=solid_idx.astype(np.int32))
    p_faces, p_border = solid_bvh.inside_solid_faces(
        pts,
        _INSIDE_DIRECTIONS,
        touching=_TOUCHING,
        most_touching=_MOST_TOUCHING,
        chunk_size=128,
        use_pallas=True,
        interpret=True,
        return_borderline=True,
    )
    x_faces, x_border = solid_bvh.inside_solid_faces(
        pts,
        _INSIDE_DIRECTIONS,
        touching=_TOUCHING,
        most_touching=_MOST_TOUCHING,
        chunk_size=128,
        use_pallas=False,
        return_borderline=True,
    )
    assert p_border.any(), "On-face / corner points must trigger borderline re-check"
    np.testing.assert_array_equal(p_border, x_border)
    np.testing.assert_array_equal(p_faces[~p_border], cpu_solid[~p_border])
    np.testing.assert_array_equal(x_faces[~x_border], cpu_solid[~x_border])

    # Verify _batch_solid_faces (GPU grid-spec path) matches CPU 0-diff across diverse grids:
    # overlapping solid+clip, overlapping solid-only (clip culled), far-outside (zero-hit), empty grid, on-face top.
    specs: list[tuple[np.ndarray, int, int, float, float]] = [
        (np.array([ox - 8.0, oy - 8.0], np.float32), 20, 24, 8.0, oz + 32.0),  # hits both solid & clip
        (np.array([ox + 8.0, oy + 8.0], np.float32), 16, 8, 8.0, oz + 32.0),  # solid only (clip culled)
        (np.array([ox + 0.0, oy + 0.0], np.float32), 9, 9, 8.0, oz + 0.0),  # grazing z=oz plane
        (np.array([ox + 500.0, oy + 500.0], np.float32), 6, 6, 8.0, oz + 32.0),  # zero-hit far away
        (np.array([ox, oy], np.float32), 0, 5, 8.0, oz + 32.0),  # empty grid
    ]

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "0")
    cpu_batch_clip = hfb._batch_solid_faces(mesh, specs, clip=True)
    cpu_batch_noclip = hfb._batch_solid_faces(mesh, specs, clip=False)

    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "1")
    gpu_batch_clip = hfb._batch_solid_faces(mesh, specs, clip=True)
    gpu_batch_noclip = hfb._batch_solid_faces(mesh, specs, clip=False)

    for cpu_t, gpu_t in zip(cpu_batch_clip, gpu_batch_clip, strict=True):
        assert len(gpu_t) == 2
        np.testing.assert_array_equal(gpu_t[0], cpu_t[0])
        np.testing.assert_array_equal(gpu_t[1], cpu_t[1])
    for cpu_t, gpu_t in zip(cpu_batch_noclip, gpu_batch_noclip, strict=True):
        assert len(gpu_t) == 1
        np.testing.assert_array_equal(gpu_t[0], cpu_t[0])

    # Zero-hit / empty points and empty mesh edge cases.
    empty_s, empty_c = mesh.solid_faces(np.zeros((0, 3), dtype=np.float64))
    assert len(empty_s) == 0
    assert len(empty_c) == 0
    assert hfb._batch_solid_faces(mesh, [], clip=True) == []
    no_clip_mesh = _box_mesh([((0.0, 0.0, 0.0), (32.0, 32.0, 32.0))], clip_mask=[False])
    nc_s, nc_c = no_clip_mesh.solid_faces(np.array([[16.0, 16.0, 16.0], [100.0, 100.0, 100.0]]))
    assert nc_s[0] >= 0
    assert nc_s[1] == -1
    assert (nc_c == -1).all()


def test_gpu_inside_solid_grids_zero_retrace_and_cached_small_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Varying batch/grid sizes trigger zero XLA retracing, and cached GPU BVH handles small (<1024) batches."""
    from mapgen.geometry.collision import _INSIDE_DIRECTIONS, _MOST_TOUCHING, _TOUCHING  # noqa: PLC0415
    from mapgen.sim import gpu_raytrace as gr  # noqa: PLC0415

    mesh = _box_mesh(
        [
            ((0.0, 0.0, 0.0), (64.0, 64.0, 64.0)),
            ((80.0, 0.0, 0.0), (144.0, 64.0, 64.0)),
        ],
        clip_mask=[False, True],
    )
    solid_idx = np.flatnonzero(~mesh.clip_faces & ~mesh.sheet_faces)
    bvh = JaxRayIntersector(mesh.vertices, mesh.faces[solid_idx], face_ids=solid_idx.astype(np.int32))

    # Simulate GPU fixed-chunk behavior (`fixed_chunk=True`) so varying counts pad to the same chunk_size.
    orig_ray_batch_size = gr._ray_batch_size
    monkeypatch.setattr(
        gr, "_ray_batch_size", lambda count, chunk_size, **kw: orig_ray_batch_size(count, chunk_size, fixed_chunk=True)
    )

    specs_a = [(np.array([0.0, 0.0], np.float32), 5, 5, 8.0, 32.0)]  # 1 grid, 25 pts
    specs_b = [
        (np.array([0.0, 0.0], np.float32), 8, 8, 8.0, 32.0),
        (np.array([-8.0, 8.0], np.float32), 10, 7, 8.0, 16.0),
        (np.array([16.0, 16.0], np.float32), 4, 4, 8.0, 48.0),
    ]  # 3 grids, 150 pts (> 128 -> 2 chunks)
    specs_c = [(np.array([4.0, 4.0], np.float32), 12, 11, 8.0, 24.0)]  # 1 grid, 132 pts

    # Warm once on specs_a.
    bvh.inside_solid_faces_grids(
        specs_a, _INSIDE_DIRECTIONS, touching=_TOUCHING, most_touching=_MOST_TOUCHING, chunk_size=128, use_pallas=False
    )
    from typing import Any, cast  # noqa: PLC0415

    gen_fn: Any = cast(Any, gr._generate_grid_points_gpu)
    xla_fn: Any = cast(Any, gr._trace_inside_solid_xla)
    gen_cache_after_warm = gen_fn._cache_size()
    xla_cache_after_warm = xla_fn._cache_size()

    # Subsequent calls with different grid counts (<=16 bucket) and varying point counts must cause ZERO retracing!
    bvh.inside_solid_faces_grids(
        specs_b, _INSIDE_DIRECTIONS, touching=_TOUCHING, most_touching=_MOST_TOUCHING, chunk_size=128, use_pallas=False
    )
    bvh.inside_solid_faces_grids(
        specs_c, _INSIDE_DIRECTIONS, touching=_TOUCHING, most_touching=_MOST_TOUCHING, chunk_size=128, use_pallas=False
    )
    assert gen_fn._cache_size() == gen_cache_after_warm
    assert xla_fn._cache_size() == xla_cache_after_warm

    # Verify cached GPU BVH is used even for small (< 1024) point batches in "auto" mode (no CPU Embree fallback).
    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "auto")
    monkeypatch.setattr(gr, "gpu_raytrace_enabled", lambda **_kw: True)
    mesh._inside_gpu_intersector[False] = bvh
    assert mesh._use_gpu_inside(16, clip=False) is True
    assert mesh._use_gpu_inside(16) is True
    small_pts = np.array([[32.0, 32.0, 32.0], [-10.0, -10.0, -10.0]], dtype=np.float64)
    res = mesh.inside_solid_faces(small_pts)
    assert res[0] >= 0
    assert res[1] == -1
    assert len(mesh._inside_casters) == 0, "Small batch with cached GPU BVH must not build CPU Embree casters"


def test_gpu_thin_walls_subchunks_multi_box_and_single_box_without_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small `_MAX_GPU_THIN_CUTS` triggers GPU multi-box splitting and single-box row-strip splitting with 0-diff."""
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    bx, by = 4096.0, -4096.0
    # Dense array of thin X-walls and thin Y-walls so both cuts and entry->exit pairs easily exceed small caps.
    box_list: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((bx - 160.0, by - 160.0, -16.0), (bx + 160.0, by + 160.0, 0.0)),
    ]
    for k in range(-96, 100, 24):
        box_list.append(((bx + k, by - 120.0, 0.0), (bx + k + 3.0, by + 120.0, 120.0)))
        box_list.append(((bx - 120.0, by + k, 16.0), (bx + 120.0, by + k + 3.0, 96.0)))
    mesh = _box_mesh(box_list)
    tris = hullfield.mesh_triangles(mesh)

    boxes = [
        np.array([bx - 128.0, by - 128.0, bx + 128.0, by + 128.0], dtype=np.float64),  # large whole-scene box
        np.array([bx - 80.0, by - 80.0, bx + 48.0, by + 64.0], dtype=np.float64),
        np.array([bx - 32.0, by - 96.0, bx + 96.0, by + 32.0], dtype=np.float64),
        np.array([bx + 0.0, by + 0.0, bx + 112.0, by + 112.0], dtype=np.float64),
        np.array([bx + 500.0, by + 500.0, bx + 564.0, by + 564.0], dtype=np.float64),  # empty box
    ]
    grids: list[tuple[np.ndarray, int, int]] = []
    cpu_walls: list[ThinWalls] = []
    for box in boxes:
        corner, nx, ny = hfb._grid(box, hfb.CELL)
        origin = corner.astype(np.float32)
        grids.append((origin, nx, ny))
        cpu_walls.append(hfb._thin_walls(tris, origin, nx, ny, hfb.CELL))
    assert sum(len(w.rays) for w in cpu_walls) > 200

    # Forbid any CPU `_thin_walls` fallback!
    monkeypatch.setattr(hfb, "_thin_walls", mock.Mock(side_effect=AssertionError("CPU _thin_walls must not be called")))
    # Force aggressive sub-chunking on BOTH multi-box chunks and single-box strips (cuts and pairs).
    monkeypatch.setattr(hfgr, "_MAX_GPU_THIN_CUTS", 80)

    # 1. Multi-box batch (len=5 -> splits boxes in half AND splits large boxes into row strips on GPU).
    gpu_multi = hfgr.thin_walls_batch_gpu(tris, grids, hfb.CELL, interpret=True)
    assert len(gpu_multi) == len(cpu_walls)
    for gpu_w, cpu_w in zip(gpu_multi, cpu_walls, strict=True):
        gr, go, gl, gh = _sorted_thin_walls(gpu_w)
        cr, co, cl, ch = _sorted_thin_walls(cpu_w)
        np.testing.assert_array_equal(gr, cr)
        np.testing.assert_array_equal(go, co)
        np.testing.assert_allclose(gl, cl, atol=1e-4, rtol=0.0)
        np.testing.assert_allclose(gh, ch, atol=1e-4, rtol=0.0)

    # 2. Single giant box (len=1 -> splits along ny for axis=0 and nx for axis=1 on GPU).
    gpu_single = hfgr.thin_walls_batch_gpu(tris, [grids[0]], hfb.CELL, interpret=True)[0]
    gr, go, gl, gh = _sorted_thin_walls(gpu_single)
    cr, co, cl, ch = _sorted_thin_walls(cpu_walls[0])
    np.testing.assert_array_equal(gr, cr)
    np.testing.assert_array_equal(go, co)
    np.testing.assert_allclose(gl, cl, atol=1e-4, rtol=0.0)
    np.testing.assert_allclose(gh, ch, atol=1e-4, rtol=0.0)


def test_gpu_upright_walls_subchunks_multi_box_and_single_box_without_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small `_MAX_GPU_SHEET_PAIRS` triggers GPU multi-box and single-box (X & Y) strip splitting with 0-diff."""
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    bx, by = -2048.0, 3072.0
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0
    for k in range(-48, 56, 16):
        v = np.array(
            [
                [bx + k, by - 48.0, 0.0],
                [bx + k, by + 48.0, 0.0],
                [bx + k, by + 48.0, 64.0],
                [bx + k, by - 48.0, 64.0],
                [bx + k, by - 48.0, 63.5],
                [bx + k, by + 48.0, 63.5],
                [bx + k, by + 48.0, 128.0],
                [bx + k, by - 48.0, 128.0],
            ],
            dtype=np.float64,
        )
        f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64) + v_off
        verts_list.append(v)
        faces_list.append(f)
        v_off += len(v)
    verts = np.concatenate(verts_list, axis=0)
    faces = np.concatenate(faces_list, axis=0)
    mesh = CollisionMesh(verts, faces, sheet_faces=np.ones(len(faces), dtype=np.bool_))
    tris = hullfield.mesh_triangles(mesh)

    boxes = [
        np.array([bx - 64.0, by - 64.0, bx + 64.0, by + 64.0], dtype=np.float64),  # large box (X-strip split)
        np.array([bx - 32.0, by - 32.0, bx + 48.0, by + 48.0], dtype=np.float64),
        np.array([bx + 0.0, by - 56.0, bx + 0.0, by + 56.0], dtype=np.float64),  # narrow box
        np.array([bx + 300.0, by + 300.0, bx + 364.0, by + 364.0], dtype=np.float64),  # empty
    ]
    cpu_walls = [hfb._upright_walls(tris, b, hfb.CELL) for b in boxes]
    assert len(cpu_walls[0].rays) > 20

    monkeypatch.setattr(
        hfb, "_upright_walls", mock.Mock(side_effect=AssertionError("CPU _upright_walls must not be called"))
    )
    monkeypatch.setattr(hfgr, "_MAX_GPU_SHEET_PAIRS", 40)

    # 1. Multi-box batch.
    gpu_multi = hfgr.upright_walls_batch_gpu(tris, boxes, hfb.CELL, interpret=True)
    for gpu_w, cpu_w in zip(gpu_multi, cpu_walls, strict=True):
        np.testing.assert_array_equal(gpu_w.rays, cpu_w.rays)
        np.testing.assert_allclose(gpu_w.low, cpu_w.low, atol=1e-4, rtol=0.0)
        np.testing.assert_allclose(gpu_w.high, cpu_w.high, atol=1e-4, rtol=0.0)
        np.testing.assert_array_equal(gpu_w.triangle, cpu_w.triangle)

    # 2. Single large box (X-strip split) + single 1-column box (Y-strip split via nx=1).
    gpu_single = hfgr.upright_walls_batch_gpu(tris, [boxes[0]], hfb.CELL, interpret=True)[0]
    np.testing.assert_array_equal(gpu_single.rays, cpu_walls[0].rays)
    np.testing.assert_allclose(gpu_single.low, cpu_walls[0].low, atol=1e-4, rtol=0.0)
    np.testing.assert_allclose(gpu_single.high, cpu_walls[0].high, atol=1e-4, rtol=0.0)
    np.testing.assert_array_equal(gpu_single.triangle, cpu_walls[0].triangle)

    # Explicitly exercise Y-strip splitting (`nx == 1, ny > 1`) via `upright_walls_batch_gpu_vram`.
    narrow_box = np.array([bx + 0.0, by - 56.0, bx + 0.0, by + 56.0], dtype=np.float64)
    corner_1, _, ny_1 = hfb._grid(narrow_box, hfb.CELL)
    spec_1col = [(narrow_box, (0.0, 0.0), corner_1, 1, ny_1, 0)]
    n_ref, r_ref, l_ref, h_ref, t_ref, _ = hfgr.upright_walls_batch_gpu_vram(tris, spec_1col, hfb.CELL, interpret=True)
    monkeypatch.setattr(hfgr, "_MAX_GPU_SHEET_PAIRS", 8)
    n_sub, r_sub, l_sub, h_sub, t_sub, _ = hfgr.upright_walls_batch_gpu_vram(tris, spec_1col, hfb.CELL, interpret=True)
    assert n_sub == n_ref
    assert n_sub > 0
    np.testing.assert_array_equal(np.asarray(r_sub)[:n_sub], np.asarray(r_ref)[:n_ref])
    np.testing.assert_allclose(np.asarray(l_sub)[:n_sub], np.asarray(l_ref)[:n_ref], atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(np.asarray(h_sub)[:n_sub], np.asarray(h_ref)[:n_ref], atol=1e-5, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(t_sub)[:n_sub], np.asarray(t_ref)[:n_ref])


def test_gpu_subchunked_thin_walls_stay_on_fixed_ladder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-subchunk `thin_walls_batch_gpu_vram` outputs always land on fixed `_THIN_WALL_LADDER` shapes."""
    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    assert hfg._THIN_WALL_LADDER == (16384, 65536, 262144, 1048576)
    assert hfg._MAX_GPU_STAND_THIN_WALLS == 1 << 20

    bx, by = 0.0, 0.0
    box_list: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((bx - 128.0, by - 128.0, -16.0), (bx + 128.0, by + 128.0, 0.0)),
    ]
    for k in range(-64, 68, 16):
        box_list.append(((bx + k, by - 96.0, 0.0), (bx + k + 3.0, by + 96.0, 96.0)))
    tris = hullfield.mesh_triangles(_box_mesh(box_list))
    boxes = [
        np.array([bx - 96.0, by - 96.0, bx + 96.0, by + 96.0], dtype=np.float64),
        np.array([bx - 48.0, by - 48.0, bx + 64.0, by + 64.0], dtype=np.float64),
    ]
    specs = []
    off = 0
    for b in boxes:
        c, nx, ny = hfb._grid(b, hfb.CELL)
        specs.append((b, (-32.0, 128.0), c, nx, ny, off))
        off += nx * ny

    monkeypatch.setattr(hfgr, "_MAX_GPU_THIN_CUTS", 64)
    n_tw_1, r1, _, _, _ = hfgr.thin_walls_batch_gpu_vram(tris, specs[:1], hfb.CELL, interpret=True)
    n_tw_2, r2, _, _, _ = hfgr.thin_walls_batch_gpu_vram(tris, specs, hfb.CELL, interpret=True)
    assert n_tw_1 > 0
    assert n_tw_2 > n_tw_1
    valid_thin_caps = (*hfg._THIN_WALL_LADDER, 256)
    assert int(r1.shape[0]) in valid_thin_caps
    assert int(r2.shape[0]) in valid_thin_caps


def test_gpu_stand_thin_walls_chunked_zero_diff_and_zero_retrace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked `_stand_thin_walls_flat_chunked_gpu` matches CPU 0-diff with zero retraces on arbitrary counts."""
    from typing import Any, cast  # noqa: PLC0415

    import jax  # noqa: PLC0415

    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415

    nx_g, ny_g = 24, 24
    total_cells = nx_g * ny_g
    floors = np.full((nx_g, ny_g, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((nx_g, ny_g, LAYERS), dtype=np.float32)
    floors[:, :, 0], free[:, :, 0] = 0.0, 160.0
    floors[:, :, 1], free[:, :, 1] = 180.0, 80.0

    rng = np.random.default_rng(123)
    rays_a = rng.integers(0, total_cells, size=210, dtype=np.int64)
    rays_all = np.concatenate([rays_a, rays_a])
    low_a = rng.uniform(10.0, 50.0, size=210)
    high_a = low_a + rng.uniform(15.0, 30.0, size=210)
    low_b = high_a - 0.005
    walls = ThinWalls(
        rays=rays_all,
        other=np.full(len(rays_all), -1, dtype=np.int64),
        low=np.concatenate([low_a, low_b]),
        high=np.concatenate([high_a, low_b + 15.0]),
    )
    cpu_fl, cpu_fr = floors.copy(), free.copy()
    hfb._stand_thin_walls(cpu_fl, cpu_fr, walls, None)

    monkeypatch.setattr(hfg, "_MAX_GPU_STAND_THIN_WALLS", 256)
    fl_d = jax.device_put(floors.reshape(-1, LAYERS))
    fr_d = jax.device_put(free.reshape(-1, LAYERS))
    w1 = jax.device_put(
        (
            walls.rays.astype(np.int32),
            walls.other.astype(np.int32),
            walls.low.astype(np.float32),
            walls.high.astype(np.float32),
        )
    )
    stand_fn: Any = cast(Any, hfg._stand_thin_walls_flat_gpu)
    fl_out_1, fr_out_1 = hfg._stand_thin_walls_flat_chunked_gpu(
        fl_d, fr_d, *w1, n_thin=len(rays_all), total_cells=total_cells, interpret=True
    )
    cache_after_first = stand_fn._cache_size()

    # Different arbitrary non-ladder count (350) must cause ZERO retraces of `_stand_thin_walls_flat_gpu`.
    w2 = jax.device_put(
        (
            walls.rays[:350].astype(np.int32),
            walls.other[:350].astype(np.int32),
            walls.low[:350].astype(np.float32),
            walls.high[:350].astype(np.float32),
        )
    )
    fl_out_2, fr_out_2 = hfg._stand_thin_walls_flat_chunked_gpu(
        fl_d, fr_d, *w2, n_thin=350, total_cells=total_cells, interpret=True
    )
    assert stand_fn._cache_size() == cache_after_first
    np.testing.assert_allclose(np.asarray(fl_out_1).reshape(floors.shape), cpu_fl, rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(fr_out_1).reshape(free.shape), cpu_fr, rtol=0.0, atol=1e-4)
    assert fl_out_2.shape == fl_d.shape
    assert fr_out_2.shape == fr_d.shape


def test_gpu_field_batch_batches_sparse_openings_and_left_inside_without_single_depths_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`build_gpu_field_batch` with `mesh.openings` and upright sheets matches CPU 0-diff with 0 `depths_gpu` calls."""
    from mapgen.geometry.collision import OPENING_CELL, Openings, _cell_keys  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    # Ground floor box + upper slab + a roof-only slab missing its underside (so `openings` cuts it open)
    # + an upright displacement sheet wall that overlaps the cut region (triggering `_left_inside`).
    base_mesh = _box_mesh(
        [
            ((-128.0, -128.0, -16.0), (128.0, 128.0, 0.0)),  # ground floor
            ((-64.0, -64.0, 64.0), (64.0, 64.0, 80.0)),  # mid slab
        ]
    )
    # Top-only cap at z=160 (outward +z normal, no bottom face -> fills downward until `openings` opens it).
    cap_v = np.array(
        [[-96.0, -96.0, 160.0], [96.0, -96.0, 160.0], [96.0, 96.0, 160.0], [-96.0, 96.0, 160.0]],
        dtype=np.float64,
    )
    cap_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64) + len(base_mesh.vertices)
    # Upright displacement sheet wall at x=16 spanning z=16..144.
    sheet_v = np.array(
        [[16.0, -48.0, 16.0], [16.0, 48.0, 16.0], [16.0, 48.0, 144.0], [16.0, -48.0, 144.0]],
        dtype=np.float64,
    )
    sheet_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64) + len(base_mesh.vertices) + len(cap_v)

    verts = np.concatenate([base_mesh.vertices, cap_v, sheet_v], axis=0)
    faces = np.concatenate([base_mesh.faces, cap_f, sheet_f], axis=0)
    clip_faces = np.zeros(len(faces), dtype=np.bool_)
    sheet_faces = np.zeros(len(faces), dtype=np.bool_)
    sheet_faces[-len(sheet_f) :] = True

    # Populate `Openings` covering cells around [-96, 96] x [-96, 96] with empty interval z=4..152.
    c_lo = int(np.floor(-96.0 / OPENING_CELL))
    c_hi = int(np.floor(96.0 / OPENING_CELL))
    grid_cells = np.stack(np.meshgrid(np.arange(c_lo, c_hi + 1), np.arange(c_lo, c_hi + 1), indexing="ij"), axis=-1)
    cell_keys = np.sort(_cell_keys(grid_cells.reshape(-1, 2).astype(np.int64)))
    openings = Openings(
        keys=cell_keys,
        low=np.full(len(cell_keys), 4.0, dtype=np.float32),
        high=np.full(len(cell_keys), 152.0, dtype=np.float32),
        mask=np.full(len(cell_keys), np.uint64((1 << 64) - 1), dtype=np.uint64),
        clip=np.ones(len(cell_keys), dtype=np.bool_),
    )
    mesh = CollisionMesh(verts, faces, clip_faces=clip_faces, sheet_faces=sheet_faces)
    mesh.openings = openings
    tris = hullfield.mesh_triangles(mesh)
    requests = [
        (np.array([-96.0, -96.0, 32.0, 32.0], dtype=np.float64), (-32.0, 192.0)),
        (np.array([-32.0, -32.0, 96.0, 96.0], dtype=np.float64), (-32.0, 192.0)),
        (np.array([256.0, 256.0, 320.0, 320.0], dtype=np.float64), (-32.0, 192.0)),  # no openings / empty
    ]

    # CPU reference via non-GPU path.
    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    cpu_hits = hullfield.field_hits_many(tris, requests)
    cpu_fields = [_field_from_hits_one(p) for p in cpu_hits]
    monkeypatch.delenv("MAPGEN_SIM_DEVICE", raising=False)

    # Forbid any call to single-item `depths_gpu` and track batched `depths_batch_gpu` calls.
    monkeypatch.setattr(
        hfg,
        "depths_gpu",
        mock.Mock(side_effect=AssertionError("Single-item depths_gpu must not be called in build_gpu_field_batch")),
    )
    batch_calls: list[tuple[int, bool]] = []
    orig_depths_batch = hfgr.depths_batch_gpu

    def _spy_depths_batch(items: object, *, need_extra: bool = True, interpret: bool = False) -> object:
        assert isinstance(items, list)
        batch_calls.append((len(items), need_extra))
        return orig_depths_batch(items, need_extra=need_extra, interpret=interpret)

    monkeypatch.setattr(hfgr, "depths_batch_gpu", _spy_depths_batch)

    gpu_batch = hfgr.build_gpu_field_batch(tris, requests, hfb.CELL, interpret=True)
    assert gpu_batch is not None
    gpu_grids = hfg.fill_fields_from_gpu_batch_device(gpu_batch, interpret=True)

    # Verify both `_open_undersides` (need_extra=False) and `_left_inside` (need_extra=True) were batched once each!
    assert (2, False) in batch_calls
    assert any(need_extra for _, need_extra in batch_calls)

    for cpu_f, (fl_d, fr_d, origin) in zip(cpu_fields, gpu_grids, strict=True):
        np.testing.assert_array_equal(origin, cpu_f.origin)
        np.testing.assert_allclose(np.asarray(fl_d), cpu_f.floors, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(np.asarray(fr_d), cpu_f.free, rtol=0.0, atol=1e-4)
    # Sanity check: openings actually opened space below the cap at z=160 so ground floor at z=0 is walkable.
    assert np.any(cpu_fields[0].floors[:, :, 0] == 0.0)


def test_merge_spans_batch_gpu_matches_cpu_exact() -> None:
    """`merge_spans_batch_gpu` matches CPU `_merge_spans` bit-for-bit across negative, inf, touching, and tie spans."""
    from mapgen.sim._hullfield_gpu import merge_spans_batch_gpu  # noqa: PLC0415

    rng = np.random.default_rng(1337)
    items = []
    # Empty and single-span items.
    items.append((np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.float64)))
    items.append((np.array([5], np.int64), np.array([-12.5]), np.array([34.25])))
    # Edge cases: -0.0 / +0.0, touching intervals, nested intervals, -inf/+inf, sub-f32 float64 ties.
    items.append(
        (
            np.array([2, 2, 2, 2, 0, 0, 0, 7, 7, 7], np.int64),
            np.array([-0.0, 10.0, 1.0, 1.0 + 1e-12, -np.inf, -5.0, 100.0, 0.0, 5.0, 5.0], np.float64),
            np.array([10.0, 20.0, 5.0, 12.0, -10.0, 50.0, np.inf, 5.0, 8.0, 7.0], np.float64),
        )
    )
    # Random multi-column overlapping spans.
    for _ in range(4):
        n = int(rng.integers(50, 300))
        col = rng.integers(0, 40, size=n, dtype=np.int64)
        lo = rng.uniform(-500.0, 500.0, size=n)
        hi = lo + rng.uniform(0.0, 80.0, size=n)
        items.append((col, lo, hi))

    cpu_res = [hfb._merge_spans(sp) for sp in items]
    gpu_res = merge_spans_batch_gpu(items, interpret=True)
    for g, c in zip(gpu_res, cpu_res, strict=True):
        for k in range(3):
            np.testing.assert_array_equal(g[k], c[k])


def test_sheet_columns_batch_gpu_matches_cpu() -> None:
    """`sheet_columns_batch_gpu` matches CPU `sheet_columns(..., upright=False)` across flat and steep sheets."""
    from mapgen.sim._hullfield_gpu_raster import sheet_columns_batch_gpu  # noqa: PLC0415

    bx, by = 2048.0, -3072.0
    verts = np.array(
        [
            # Flat horizontal displacement quad
            [bx + 0.0, by + 0.0, 12.0],
            [bx + 40.0, by + 0.0, 12.0],
            [bx + 40.0, by + 40.0, 16.0],
            [bx + 0.0, by + 40.0, 16.0],
            # Steep displacement triangle
            [bx + 16.0, by + 8.0, 0.0],
            [bx + 20.0, by + 8.0, 64.0],
            [bx + 20.0, by + 48.0, 64.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int64)
    mesh = CollisionMesh(verts, faces, sheet_faces=np.ones(len(faces), dtype=np.bool_))
    tris = hullfield.mesh_triangles(mesh)
    boxes = [
        np.array([bx - 8.0, by - 8.0, bx + 48.0, by + 48.0], dtype=np.float64),
        np.array([bx + 200.0, by + 200.0, bx + 264.0, by + 264.0], dtype=np.float64),
    ]
    cpu_sh = [hfb.sheet_columns(tris, b, hfb.CELL, upright=False) for b in boxes]
    gpu_sh = sheet_columns_batch_gpu(tris, boxes, hfb.CELL, interpret=True)
    assert len(cpu_sh[0].rays) > 0
    assert len(gpu_sh[1].rays) == 0
    for g, c in zip(gpu_sh, cpu_sh, strict=True):
        # Compare sorted by (ray, triangle, low, high) since batch order may differ from CPU order.
        go = np.lexsort((g.high, g.low, g.triangle, g.rays))
        co = np.lexsort((c.high, c.low, c.triangle, c.rays))
        np.testing.assert_array_equal(g.rays[go], c.rays[co])
        np.testing.assert_array_equal(g.triangle[go], c.triangle[co])
        np.testing.assert_allclose(g.low[go], c.low[co], atol=1e-4, rtol=0.0)
        np.testing.assert_allclose(g.high[go], c.high[co], atol=1e-4, rtol=0.0)


def test_gpu_sheet_columns_subchunks_multi_box_and_single_box_without_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small `_MAX_GPU_SHEET_PAIRS` triggers GPU multi-box and single-box strip splits in `sheet_columns_batch_gpu`."""
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    bx, by = 1024.0, -2048.0
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0
    for k in range(-48, 48, 16):
        v = np.array(
            [
                [bx + k, by - 48.0, 8.0 + k * 0.1],
                [bx + k + 16.0, by - 48.0, 10.0 + k * 0.1],
                [bx + k + 16.0, by + 48.0, 14.0 + k * 0.1],
                [bx + k, by + 48.0, 12.0 + k * 0.1],
            ],
            dtype=np.float64,
        )
        f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64) + v_off
        verts_list.append(v)
        faces_list.append(f)
        v_off += len(v)
    mesh = CollisionMesh(
        np.concatenate(verts_list, axis=0),
        np.concatenate(faces_list, axis=0),
        sheet_faces=np.ones(2 * len(verts_list), dtype=np.bool_),
    )
    tris = hullfield.mesh_triangles(mesh)
    boxes = [
        np.array([bx - 56.0, by - 56.0, bx + 56.0, by + 56.0], dtype=np.float64),
        np.array([bx - 32.0, by - 32.0, bx + 48.0, by + 48.0], dtype=np.float64),
        np.array([bx + 0.0, by - 48.0, bx + 0.0, by + 48.0], dtype=np.float64),
        np.array([bx + 400.0, by + 400.0, bx + 464.0, by + 464.0], dtype=np.float64),
    ]
    cpu_sh = [hfb.sheet_columns(tris, b, hfb.CELL, upright=False) for b in boxes]
    assert len(cpu_sh[0].rays) > 40

    monkeypatch.setattr(
        hfgr, "sheet_columns", mock.Mock(side_effect=AssertionError("CPU sheet_columns must not be called"))
    )
    monkeypatch.setattr(hfgr, "_MAX_GPU_SHEET_PAIRS", 40)

    def _assert_sheets_match(got: hfb.SheetWalls, exp: hfb.SheetWalls) -> None:
        go = np.lexsort((got.high, got.low, got.triangle, got.rays))
        co = np.lexsort((exp.high, exp.low, exp.triangle, exp.rays))
        np.testing.assert_array_equal(got.rays[go], exp.rays[co])
        np.testing.assert_array_equal(got.triangle[go], exp.triangle[co])
        np.testing.assert_allclose(got.low[go], exp.low[co], atol=1e-4, rtol=0.0)
        np.testing.assert_allclose(got.high[go], exp.high[co], atol=1e-4, rtol=0.0)

    gpu_multi = hfgr.sheet_columns_batch_gpu(tris, boxes, hfb.CELL, interpret=True)
    for g, c in zip(gpu_multi, cpu_sh, strict=True):
        _assert_sheets_match(g, c)

    gpu_single = hfgr.sheet_columns_batch_gpu(tris, [boxes[0]], hfb.CELL, interpret=True)[0]
    _assert_sheets_match(gpu_single, cpu_sh[0])


def test_solid_spans_indexed_full_cell_and_full_in_match_scalar_reference() -> None:
    """`solid_spans_indexed` `full_cell` (boxes) and `may_hit`/`full_in` (prisms + wedges) match `solid_spans`."""
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    from mapgen.geometry._openings_fast import SolidIndex, solid_spans_indexed  # noqa: PLC0415
    from mapgen.geometry.collision import Solid, solid_spans  # noqa: PLC0415

    def _make_box_solid(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Solid:
        nrm = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
        dst = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], dtype=np.float64)
        return Solid(nrm, dst, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64))

    def _make_hull_solid(pts: np.ndarray) -> Solid:
        hull = ConvexHull(pts)
        eq = hull.equations
        nrm = eq[:, :3].copy()
        dst = -eq[:, 3].copy()
        return Solid(nrm, dst, pts.min(axis=0), pts.max(axis=0))

    # 1. Large axis box covering many full cells + partial border cells.
    box_big = _make_box_solid((-20.5, -18.25, 0.0), (44.5, 36.75, 64.0))
    # 2. Small axis box fitting strictly inside one cell (never triggers full_cell).
    box_small = _make_box_solid((10.0, 10.0, 8.0), (14.0, 14.0, 24.0))
    # 3. Rotated octagonal vertical prism (pu==0, pd==0 -> triggers may_hit + full_in + partial).
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False) + 0.3
    ring = np.column_stack([24.0 + 28.0 * np.cos(angles), 16.0 + 28.0 * np.sin(angles)])
    prism_pts = np.vstack([np.column_stack([ring, np.full(8, -12.0)]), np.column_stack([ring, np.full(8, 48.0)])])
    prism = _make_hull_solid(prism_pts)
    # 4. Sloped convex wedge (pu > 0 -> triggers may_hit, must NOT use full_in).
    wedge_pts = np.array(
        [
            [-16.0, -16.0, 0.0],
            [32.0, -16.0, 0.0],
            [32.0, 32.0, 0.0],
            [-16.0, 32.0, 0.0],
            [-16.0, -16.0, 40.0],
            [-16.0, 32.0, 40.0],
            [32.0, 0.0, 12.0],
        ],
        dtype=np.float64,
    )
    wedge = _make_hull_solid(wedge_pts)
    solids = [box_big, box_small, prism, wedge]
    idx = SolidIndex(solids)

    gx, gy = np.meshgrid(np.arange(-5, 9, dtype=np.int64), np.arange(-5, 9, dtype=np.int64), indexing="ij")
    cells = np.column_stack([gx.ravel(), gy.ravel()])

    for offsets in (
        np.array([[3.5, 3.5]], dtype=np.float64),
        np.array([[0.5, 0.5], [0.5, 4.5], [4.5, 0.5], [4.5, 4.5]], dtype=np.float64),
        np.array([[1.25, 2.75], [6.5, 1.0], [3.0, 7.25]], dtype=np.float64),
    ):
        ref = hfb._merge_spans(solid_spans(solids, cells, offsets))
        got = hfb._merge_spans(solid_spans_indexed(idx, cells, offsets))
        for k in range(3):
            np.testing.assert_array_equal(got[k], ref[k])


def test_eval_cvx_pairs_5shifts_gpu_sparse_scan_matches_cpu_exact() -> None:
    """Single sparse `mask` scan in `eval_cvx_pairs_5shifts_gpu` matches CPU `_eval_cvx_chunk_5shifts` bit-for-bit."""
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    from mapgen.geometry._openings_fast import SolidIndex, _concat_spans, _eval_cvx_chunk_5shifts  # noqa: PLC0415
    from mapgen.geometry._openings_gpu import eval_cvx_pairs_5shifts_gpu  # noqa: PLC0415
    from mapgen.geometry.collision import Solid  # noqa: PLC0415

    def _hull_solid(pts: np.ndarray) -> Solid:
        hull = ConvexHull(pts)
        eq = hull.equations
        return Solid(eq[:, :3].copy(), -eq[:, 3].copy(), pts.min(axis=0), pts.max(axis=0))

    # Vertical prism + sloped wedge + distant prism (tests empty mask path too).
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + 0.25
    ring = np.column_stack([12.0 + 14.0 * np.cos(angles), 10.0 + 14.0 * np.sin(angles)])
    prism = _hull_solid(np.vstack([np.column_stack([ring, np.zeros(6)]), np.column_stack([ring, np.full(6, 32.0)])]))
    wedge = _hull_solid(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [24.0, 0.0, 0.0],
                [12.0, 24.0, 0.0],
                [0.0, 0.0, 28.0],
                [12.0, 24.0, 8.0],
            ],
            dtype=np.float64,
        )
    )
    far_ring = ring + np.array([500.0, 500.0])
    far_prism = _hull_solid(
        np.vstack([np.column_stack([far_ring, np.zeros(6)]), np.column_stack([far_ring, np.full(6, 16.0)])])
    )
    idx = SolidIndex([prism, wedge, far_prism])

    gx, gy = np.meshgrid(np.arange(-1, 5, dtype=np.int64), np.arange(-1, 5, dtype=np.int64), indexing="ij")
    cells = np.column_stack([gx.ravel(), gy.ravel()])

    for sid_val in range(3):
        bi = int(idx.bucket_id[sid_val])
        bucket = idx.buckets[bi]
        assert bucket is not None
        ps = np.full(len(cells), sid_val, dtype=np.intp)
        pc = np.arange(len(cells), dtype=np.int64)
        mx = cells[pc, 0].astype(np.float64) * 8.0 + 4.0
        my = cells[pc, 1].astype(np.float64) * 8.0 + 4.0

        cpu_out: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(5)]
        _eval_cvx_chunk_5shifts(idx, bucket, ps, pc, cells=cells, out=cpu_out)

        gpu_out: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(5)]
        ok = eval_cvx_pairs_5shifts_gpu(
            idx, bucket, ps, pc, cells=cells, mx=mx, my=my, c_dot=None, out=gpu_out, interpret=True
        )
        assert ok
        for s_i in range(5):
            c_sp = _concat_spans(cpu_out[s_i])
            g_sp = _concat_spans(gpu_out[s_i])
            for k in range(3):
                np.testing.assert_array_equal(g_sp[k], c_sp[k])


def test_unended_columns_skip_helpers_and_sorted_merge() -> None:
    """Verify `_same_openings_clip`, `_same_sheet_faces_in_box`, and `_merge_sorted_disjoint_widened`."""
    from mapgen.geometry.collision import Openings, _cell_keys  # noqa: PLC0415

    # 1. `_merge_sorted_disjoint_widened` matches `_merge_spans` on widened sorted disjoint intervals.
    sp = (
        np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int64),
        np.array([0.0, 1.5, 10.0, -5.0, 5.0, 0.0, 0.8], dtype=np.float64),
        np.array([1.0, 2.0, 12.0, -4.0, 6.0, 0.5, 1.2], dtype=np.float64),
    )
    widened = hfb._as_stored(sp)
    got_m = hfb._merge_sorted_disjoint_widened(widened)
    ref_m = hfb._merge_spans(widened)
    for k in range(3):
        np.testing.assert_array_equal(got_m[k], ref_m[k])

    # 2. `_same_openings_clip` detects differences only on queried cells.
    c0 = np.array([[0, 0], [1, 0]], dtype=np.int64)
    c1 = np.array([[2, 0]], dtype=np.int64)
    k0, k1 = _cell_keys(c0), _cell_keys(c1)
    op = Openings(
        keys=np.array([k0[0], k0[0], k1[0], k1[0]], dtype=np.int64),
        low=np.array([4.0, 4.0, 4.0, 4.0], dtype=np.float32),
        high=np.array([64.0, 64.0, 64.0, 32.0], dtype=np.float32),
        mask=np.array([15, 15, 15, 15], dtype=np.uint64),
        clip=np.array([False, True, False, True], dtype=np.bool_),
    )
    assert hfb._same_openings_clip(op, c0) is True
    assert hfb._same_openings_clip(op, c1) is False
    assert hfb._same_openings_clip(op, np.vstack([c0, c1])) is False
    assert hfb._same_openings_clip(None, c1) is True

    # 3. `_same_sheet_faces_in_box` detects `no_floor` sheet inside box but ignores it outside box.
    v = np.array([[0.0, 0.0, 10.0], [16.0, 0.0, 10.0], [16.0, 16.0, 10.0]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int64)
    tris_same = hullfield.mesh_triangles(CollisionMesh(v, f, sheet_faces=np.array([True])))
    assert hfb._same_sheet_faces_in_box(
        tris_same, hfb.sight_triangles(tris_same), np.array([-8.0, -8.0, 24.0, 24.0]), hfb.CELL
    )
    tris_diff = hullfield.mesh_triangles(
        CollisionMesh(v, f, sheet_faces=np.array([True]), no_floor_faces=np.array([True]))
    )
    assert not hfb._same_sheet_faces_in_box(
        tris_diff, hfb.sight_triangles(tris_diff), np.array([-8.0, -8.0, 24.0, 24.0]), hfb.CELL
    )
    assert hfb._same_sheet_faces_in_box(
        tris_diff, hfb.sight_triangles(tris_diff), np.array([100.0, 100.0, 132.0, 132.0]), hfb.CELL
    )


def test_unended_and_opening_cells_parts_gpu_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_unended_parts_gpu` and `_opening_cells_parts_gpu` match CPU 0-diff with differing & identical clip openings."""
    from mapgen.geometry.collision import OPENING_CELL, Openings, Solid, _cell_keys  # noqa: PLC0415

    # Top-only cap at z=120 (unended without openings); openings only opens it for clip=True, NOT clip=False!
    cap_v = np.array(
        [[-32.0, -32.0, 120.0], [32.0, -32.0, 120.0], [32.0, 32.0, 120.0], [-32.0, 32.0, 120.0]],
        dtype=np.float64,
    )
    cap_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    base_mesh = _box_mesh([((-48.0, -48.0, -16.0), (48.0, 48.0, 0.0))])
    verts = np.concatenate([base_mesh.vertices, cap_v], axis=0)
    faces = np.concatenate([base_mesh.faces, cap_f + len(base_mesh.vertices)], axis=0)
    mesh = CollisionMesh(verts, faces)
    c_lo, c_hi = int(np.floor(-32.0 / OPENING_CELL)), int(np.floor(32.0 / OPENING_CELL))
    grid_c = np.stack(np.meshgrid(np.arange(c_lo, c_hi + 1), np.arange(c_lo, c_hi + 1), indexing="ij"), axis=-1)
    op_cells = grid_c.reshape(-1, 2).astype(np.int64)
    op_keys = np.sort(_cell_keys(op_cells))
    mesh.openings = Openings(
        keys=op_keys,
        low=np.full(len(op_keys), 0.0, dtype=np.float32),
        high=np.full(len(op_keys), 120.0, dtype=np.float32),
        mask=np.full(len(op_keys), np.uint64((1 << 64) - 1), dtype=np.uint64),
        clip=np.ones(len(op_keys), dtype=np.bool_),
    )
    box = np.array([-40.0, -40.0, 40.0, 40.0], dtype=np.float64)
    windows = [(-16.0, 160.0)]
    floor_nrm = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    floor_dst = np.array([48.0, 48.0, 48.0, 48.0, 0.0, 16.0], dtype=np.float64)
    floor_solid = Solid(
        floor_nrm,
        floor_dst,
        np.array([-48.0, -48.0, -16.0], dtype=np.float64),
        np.array([48.0, 48.0, 0.0], dtype=np.float64),
    )
    solids: tuple[list[Solid], list[Solid]] = ([floor_solid], [])

    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    cpu_unended = hfb.unended_columns(mesh, box, windows, solids)
    assert len(cpu_unended) > 0

    parts = hfb._parts(box, hfb.PART_SIDE)
    searched = hfb._searched(mesh, windows, solids)
    gpu_unended = np.unique(
        np.concatenate(hfb._unended_parts_gpu(parts, searched, opening_cell_keys=op_keys)),
        axis=0,
    )
    np.testing.assert_array_equal(gpu_unended, cpu_unended)

    # Identical clip=True/False openings (exercises `_same_whole_and_sight` skip + O(N) sorted merge).
    mesh.openings = Openings(
        keys=np.concatenate([op_keys, op_keys]),
        low=np.full(2 * len(op_keys), 0.0, dtype=np.float32),
        high=np.full(2 * len(op_keys), 120.0, dtype=np.float32),
        mask=np.full(2 * len(op_keys), np.uint64((1 << 64) - 1), dtype=np.uint64),
        clip=np.concatenate([np.zeros(len(op_keys), dtype=np.bool_), np.ones(len(op_keys), dtype=np.bool_)]),
    )
    cpu_unended_both = hfb.unended_columns(mesh, box, windows, solids)
    searched_both = hfb._searched(mesh, windows, solids)
    gpu_unended_both = np.unique(
        np.concatenate(hfb._unended_parts_gpu(parts, searched_both, opening_cell_keys=op_keys)),
        axis=0,
    )
    np.testing.assert_array_equal(gpu_unended_both, cpu_unended_both)
    assert len(gpu_unended_both) == 0

    # `_opening_cells_parts_gpu` (parallel `grids_of`, cached `owned_mask`/`col_grid`, parallel `_more_than`).
    mesh_no_op = CollisionMesh(verts, faces)
    cpu_open_cells = hfb.opening_cells(mesh_no_op, box, windows, solids)
    searched_op = hfb._searched(mesh_no_op, windows, solids)
    gpu_found = hfb._opening_cells_parts_gpu(parts, searched_op)
    near = np.array([[dx, dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=np.int64)
    gpu_open_cells = np.unique((np.unique(np.concatenate(gpu_found), axis=0)[:, None] + near).reshape(-1, 2), axis=0)
    np.testing.assert_array_equal(gpu_open_cells, cpu_open_cells)
    assert len(gpu_open_cells) > 0


@pytest.mark.parametrize("cell", [8.0, 4.0, 16.0])
def test_mark_openings_over_box_matches_openings_over_exact(cell: float) -> None:
    """`_mark_openings_over_box` must match dense `openings.over(...)` bit-for-bit across quadrants and cell sizes."""
    from mapgen.geometry.collision import Openings, _cell_keys  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import _mark_openings_over_box  # noqa: PLC0415

    cells = np.array(
        [
            [-12, -8],
            [-12, 0],
            [-12, 5],
            [-3, -2],
            [-1, -1],
            [0, -1],
            [0, 0],
            [3, 4],
            [15, -7],
            [15, 12],
        ],
        dtype=np.int64,
    )
    keys = np.sort(_cell_keys(cells))
    openings = Openings(
        keys=keys,
        low=np.zeros(len(keys), dtype=np.float32),
        high=np.full(len(keys), 64.0, dtype=np.float32),
        mask=np.ones(len(keys), dtype=np.uint64),
        clip=np.ones(len(keys), dtype=np.bool_),
    )
    cases = [
        (np.array([-104.5, -72.5], dtype=np.float32), 32, 28),
        (np.array([-16.5, -16.5], dtype=np.float32), 12, 10),
        (np.array([200.5, 200.5], dtype=np.float32), 16, 16),
    ]
    for origin, nx, ny in cases:
        got = np.zeros(nx * ny, dtype=np.bool_)
        _mark_openings_over_box(openings, origin, nx, ny, cell=cell, out=got)
        xy = origin.astype(np.float64) + np.stack(np.divmod(np.arange(nx * ny), ny), axis=1) * cell
        expected = openings.over(xy)
        np.testing.assert_array_equal(got, expected)

    empty = Openings(
        keys=np.zeros(0, dtype=np.int64),
        low=np.zeros(0, dtype=np.float32),
        high=np.zeros(0, dtype=np.float32),
        mask=np.zeros(0, dtype=np.uint64),
        clip=np.zeros(0, dtype=np.bool_),
    )
    got_empty = np.zeros(64, dtype=np.bool_)
    _mark_openings_over_box(empty, np.array([-8.5, -8.5], dtype=np.float32), 8, 8, cell=cell, out=got_empty)
    assert not got_empty.any()


def test_device_get_prefix_matches_full_readback_and_uses_ladder_cap() -> None:
    """`_device_get_prefix` must return exact prefixes while slicing on device to a power-of-4 ladder cap."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim._hullfield_gpu import (  # noqa: PLC0415
        _d2h_ladder_cap,
        _device_get_prefix,
        _slice_prefix_gpu,
    )

    assert _d2h_ladder_cap(1, 65536) == 1024
    assert _d2h_ladder_cap(1024, 65536) == 1024
    assert _d2h_ladder_cap(1025, 65536) == 4096
    assert _d2h_ladder_cap(4096, 65536) == 4096
    assert _d2h_ladder_cap(5000, 65536) == 16384
    assert _d2h_ladder_cap(65536, 65536) == 65536
    assert _d2h_ladder_cap(2000, 2048) == 2048

    length = 16384
    a = jnp.arange(length, dtype=jnp.int32)
    b = jnp.arange(length, dtype=jnp.float32) * 0.25
    caps_seen: list[int] = []

    def _spy_slice(arrays: tuple[jax.Array, ...], *, cap: int) -> tuple[jax.Array, ...]:
        caps_seen.append(cap)
        return _slice_prefix_gpu(arrays, cap=cap)

    with mock.patch("mapgen.sim._hullfield_gpu._slice_prefix_gpu", side_effect=_spy_slice):
        for n, expected_cap in [(17, 1024), (1024, 1024), (2500, 4096), (16384, None)]:
            caps_seen.clear()
            got_a, got_b = _device_get_prefix((a, b), n)
            np.testing.assert_array_equal(got_a, np.arange(n, dtype=np.int32))
            np.testing.assert_array_equal(got_b, np.arange(n, dtype=np.float32) * 0.25)
            if expected_cap is None:
                assert caps_seen == []
            else:
                assert caps_seen == [expected_cap]


def test_flat_device_grids_walk_stand_mover_and_settled_match_cpu_small_and_large() -> None:
    """Flat-indexed device grids match CPU 3D grids bit-for-bit across small and large boxes."""
    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415
    from mapgen.sim import borderledges  # noqa: PLC0415

    # Floor with a thin wall partition and a raised step ledge, spanning > 256 cells along X when wide.
    mesh = _box_mesh(
        [
            ((-1200.0, -200.0, -16.0), (1200.0, 200.0, 0.0)),
            ((0.0, -120.0, 0.0), (3.0, 40.0, 120.0)),  # thin wall (< CELL=8)
            ((240.0, -200.0, 0.0), (480.0, 200.0, 12.0)),  # step-up platform
            ((-1200.0, -200.0, 0.0), (1200.0, -184.0, 160.0)),  # south wall
        ]
    )
    tris = hullfield.mesh_triangles(mesh)
    requests = [
        # Small shifted box (~24x24 cells, well below 64)
        (np.array([-96.0, -96.0, 96.0, 96.0], dtype=np.float64), (-32.0, 160.0)),
        # Medium box (~48x32 cells)
        (np.array([-160.0, -128.0, 224.0, 128.0], dtype=np.float64), (-32.0, 160.0)),
        # Large box (> 256 cells along X: 2112u / 8 = 264 cells)
        (np.array([-1056.0, -160.0, 1056.0, 160.0], dtype=np.float64), (-32.0, 160.0)),
    ]

    cpu_parts = hullfield.field_hits_many(tris, requests)
    cpu_fields = [_field_from_hits_one(p) for p in cpu_parts]
    cpu_grids = [(f.floors, f.free, f.origin) for f in cpu_fields]

    gpu_batch = hfgr.build_gpu_field_batch(tris, requests, hfb.CELL, interpret=True)
    assert gpu_batch is not None
    flat_grids = hfg.fill_fields_from_gpu_batch_device(gpu_batch, interpret=True, flat=True)

    assert len(flat_grids) == len(requests)
    assert all(len(g) == 6 for g in flat_grids)
    assert flat_grids[0][0] is flat_grids[1][0] is flat_grids[2][0]

    starts = np.array([[-64.0, -32.0, 0.0], [-64.0, 64.0, 0.0], [-64.0, -192.0, 0.0]], dtype=np.float32)
    ends = np.array([[64.0, -32.0, 0.0], [64.0, 64.0, 0.0], [64.0, -192.0, 0.0]], dtype=np.float32)

    cpu_walk = hullroutes._walk_jobs([(g, starts, ends, 64) for g in cpu_grids])
    flat_walk = hullroutes._walk_jobs([(g, starts, ends, 64) for g in flat_grids])
    for got, exp in zip(flat_walk, cpu_walk, strict=True):
        np.testing.assert_array_equal(got, exp)

    cpu_stand = hullroutes._standing_jobs([(g, starts) for g in cpu_grids])
    flat_stand = hullroutes._standing_jobs([(g, starts) for g in flat_grids])
    for got, exp in zip(flat_stand, cpu_stand, strict=True):
        np.testing.assert_array_equal(got, exp)

    cpu_mover = hullroutes.mover_passes_jobs([(g, starts, ends, 16.0) for g in cpu_grids], step=16.0)
    flat_mover = hullroutes.mover_passes_jobs([(g, starts, ends, 16.0) for g in flat_grids], step=16.0)
    for got, exp in zip(flat_mover, cpu_mover, strict=True):
        np.testing.assert_array_equal(got, exp)

    feet = np.stack([starts, starts, starts], axis=0)
    cpu_settled = borderledges._settled(cpu_grids, feet)
    flat_settled = borderledges._settled(flat_grids, feet)
    np.testing.assert_allclose(flat_settled, cpu_settled, rtol=0.0, atol=1e-4)


def test_thin_and_upright_walls_deduplicate_shared_xy_boxes_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-height-band batches sharing XY boxes compute thin/upright walls once per unique XY box."""
    from typing import Any  # noqa: PLC0415

    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    # Solid floor + thin wall (< CELL=8) + upright displacement sheet wall across Box A & Box C, empty Box B.
    solid_mesh = _box_mesh(
        [
            ((-240.0, -240.0, -16.0), (240.0, 240.0, 0.0)),
            ((16.0, -120.0, 0.0), (19.0, 120.0, 180.0)),  # thin wall in Box A
            ((140.0, -80.0, 0.0), (143.0, 80.0, 140.0)),  # thin wall in Box C
        ]
    )
    # Add two upright displacement sheet triangles (vertical wall at x=-40 in Box A and x=160 in Box C).
    sheet_verts = np.array(
        [
            [-40.0, -64.0, 0.0],
            [-40.0, 64.0, 0.0],
            [-40.0, 64.0, 128.0],
            [-40.0, -64.0, 128.0],
            [160.0, -48.0, 0.0],
            [160.0, 48.0, 0.0],
            [160.0, 48.0, 112.0],
            [160.0, -48.0, 112.0],
        ],
        dtype=np.float64,
    )
    base_v = len(solid_mesh.vertices)
    sheet_faces = np.array(
        [
            [base_v + 0, base_v + 1, base_v + 2],
            [base_v + 0, base_v + 2, base_v + 3],
            [base_v + 4, base_v + 5, base_v + 6],
            [base_v + 4, base_v + 6, base_v + 7],
        ],
        dtype=np.int64,
    )
    mesh = CollisionMesh(
        vertices=np.vstack([solid_mesh.vertices, sheet_verts]),
        faces=np.vstack([solid_mesh.faces, sheet_faces]),
        sheet_faces=np.concatenate([solid_mesh.sheet_faces, np.ones(len(sheet_faces), dtype=np.bool_)]),
        no_floor_faces=np.concatenate([solid_mesh.no_floor_faces, np.zeros(len(sheet_faces), dtype=np.bool_)]),
    )
    tris = hullfield.mesh_triangles(mesh)

    box_a = np.array([-96.0, -96.0, 64.0, 96.0], dtype=np.float64)
    box_b = np.array([-224.0, 144.0, -144.0, 224.0], dtype=np.float64)  # no thin/upright walls
    box_c = np.array([96.0, -96.0, 208.0, 96.0], dtype=np.float64)
    # Uneven multiplicities: Box A x 3 bands, Box B x 1 band, Box C x 2 bands (6 requests, 3 unique XY boxes).
    requests = [
        (box_a, (-32.0, 96.0)),
        (box_a, (32.0, 160.0)),
        (box_b, (-32.0, 128.0)),
        (box_c, (-32.0, 128.0)),
        (box_a, (-16.0, 192.0)),
        (box_c, (16.0, 160.0)),
    ]

    thin_chunk_lens: list[int] = []
    orig_thin_chunk = hfgr._thin_walls_axis_chunk_vram

    def _spy_thin(*args: Any, **kwargs: Any) -> Any:
        thin_chunk_lens.append(len(args[1]))
        return orig_thin_chunk(*args, **kwargs)

    upright_chunk_lens: list[int] = []
    orig_upright_chunk = hfgr._upright_walls_chunk_vram

    def _spy_upright(*args: Any, **kwargs: Any) -> Any:
        upright_chunk_lens.append(len(args[1]))
        return orig_upright_chunk(*args, **kwargs)

    monkeypatch.setattr(hfgr, "_thin_walls_axis_chunk_vram", _spy_thin)
    monkeypatch.setattr(hfgr, "_upright_walls_chunk_vram", _spy_upright)

    gpu_batch = hfgr.build_gpu_field_batch(tris, requests, hfb.CELL, interpret=True)
    assert gpu_batch is not None
    # Both thin and upright walls must have run on only the 3 unique XY boxes, not all 6 requests.
    assert thin_chunk_lens == [3, 3]  # 2 axes x 3 unique boxes
    assert upright_chunk_lens == [3]

    # Exact parity against CPU across all 6 multi-band requests.
    cpu_parts = hullfield.field_hits_many(tris, requests)
    cpu_fields = [_field_from_hits_one(p) for p in cpu_parts]
    gpu_grids = hfg.fill_fields_from_gpu_batch_device(gpu_batch, interpret=True)
    for cpu_f, (fl_d, fr_d, orig) in zip(cpu_fields, gpu_grids, strict=True):
        np.testing.assert_array_equal(orig, cpu_f.origin)
        np.testing.assert_array_equal(np.isfinite(np.asarray(fl_d)), np.isfinite(cpu_f.floors))
        np.testing.assert_array_equal(np.isposinf(np.asarray(fl_d)), np.isposinf(cpu_f.floors))
        np.testing.assert_allclose(np.asarray(fl_d), cpu_f.floors, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(np.asarray(fr_d), cpu_f.free, rtol=0.0, atol=1e-4)


def test_gpu_chunk_helpers_use_device_get_prefix_with_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_run_stretches_gpu_chunk`, `_run_depths_gpu_chunk`, and `_run_merge_spans_gpu_chunk` must use
    `_device_get_prefix` instead of full-buffer `jax.device_get` and match CPU bit-for-bit."""
    from typing import Any  # noqa: PLC0415

    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415

    mesh = _box_mesh(
        [
            ((-96.0, -96.0, -16.0), (96.0, 96.0, 0.0)),
            ((-32.0, -32.0, 16.0), (32.0, 32.0, 64.0)),
            ((16.0, -48.0, 32.0), (64.0, 48.0, 96.0)),
        ]
    )
    tris = hullfield.mesh_triangles(mesh)
    box = np.array([-80.0, -80.0, 80.0, 80.0], dtype=np.float64)
    hits = hullfield.field_hits(tris, box, (-32.0, 128.0))

    prefix_calls: list[int] = []
    orig_prefix = hfg._device_get_prefix

    def _spy_prefix(arrays: tuple[Any, ...], n: int) -> tuple[np.ndarray, ...]:
        prefix_calls.append(n)
        return orig_prefix(arrays, n)

    monkeypatch.setattr(hfg, "_device_get_prefix", _spy_prefix)

    # 1. solid_stretches_batch_gpu -> _run_stretches_gpu_chunk
    got_st = hfg.solid_stretches_batch_gpu([(hits, -32.0, None)], interpret=True)[0]
    ref_st = hfb.solid_stretches(hits, -32.0)
    assert len(prefix_calls) == 1
    for g, r in zip(got_st, ref_st, strict=True):
        np.testing.assert_array_equal(g, r)

    # 2. depths_batch_gpu -> _run_depths_gpu_chunk (both need_extra=True and need_extra=False)
    some = np.arange(len(hits.rays), dtype=np.int64)
    for need_extra in (True, False):
        prefix_calls.clear()
        got_dp = hfg.depths_batch_gpu([(hits, some, None)], need_extra=need_extra, interpret=True)[0]
        ref_dp = hfb._depths(hits, some, None)
        assert prefix_calls == [len(some)]
        for k in range(4 if need_extra else 3):
            np.testing.assert_array_equal(got_dp[k], ref_dp[k])

    # 3. merge_spans_batch_gpu -> _run_merge_spans_gpu_chunk
    col = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
    lo = np.array([0.0, 5.0, 20.0, -10.0, -5.0, 1.0, 10.0], dtype=np.float64)
    hi = np.array([10.0, 15.0, 25.0, 0.0, 3.0, 4.0, 12.0], dtype=np.float64)
    prefix_calls.clear()
    got_ms = hfg.merge_spans_batch_gpu([(col, lo, hi)], interpret=True)[0]
    ref_ms = hfb._merge_spans((col, lo, hi))
    assert prefix_calls == [len(ref_ms[0])]
    for g, r in zip(got_ms, ref_ms, strict=True):
        np.testing.assert_array_equal(g, r)


def test_vram_openings_and_unended_eliminate_tile_and_stretch_roundtrips() -> None:
    """VRAM-resident `opening_cells_with_parts` and `unended_columns` skip tile materialization & host stretch H2D."""
    from typing import Any  # noqa: PLC0415

    from mapgen.geometry.collision import openings_among  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    mesh, (view_solids, clip_solids) = _open_bottom_test_scene()
    solids: Any = (view_solids, clip_solids)
    box = np.array([-160.0, -160.0, 160.0, 160.0], dtype=np.float64)
    windows = [(-32.0, 160.0), (-32.0, 224.0)]

    with mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=False):
        cpu_cells, cpu_active = hfb.opening_cells_with_parts(mesh, box, windows, solids, side=16)
        cpu_unended_before = hfb.unended_columns(mesh, box, windows, solids, side=16)

    with (
        mock.patch("mapgen.sim._hullfield_gpu.gpu_hullfield_available", return_value=True),
        mock.patch.object(
            hfgr,
            "tile_hits_many_gpu",
            side_effect=AssertionError("tile_hits_many_gpu must not be called in VRAM openings path"),
        ),
        mock.patch.object(
            hfgr,
            "_materialize_chunk_tiles",
            side_effect=AssertionError("_materialize_chunk_tiles must not be called in VRAM openings path"),
        ),
        mock.patch.object(
            hfg,
            "solid_stretches_batch_gpu",
            side_effect=AssertionError("solid_stretches_batch_gpu must not be called in VRAM openings path"),
        ),
    ):
        part_cache: dict[int, Any] = {}
        gpu_cells, gpu_active = hfb.opening_cells_with_parts(mesh, box, windows, solids, side=16, part_cache=part_cache)
        np.testing.assert_array_equal(gpu_cells, cpu_cells)
        assert gpu_active == cpu_active
        assert len(part_cache) == len(gpu_active)

        gpu_unended_before = hfb.unended_columns(
            mesh,
            box,
            windows,
            solids,
            side=16,
            active_parts=gpu_active,
            opening_cell_coords=gpu_cells,
            part_cache=dict(part_cache),
        )
        np.testing.assert_array_equal(gpu_unended_before, cpu_unended_before)

        mesh.openings = openings_among(solids[0], solids[1], gpu_cells)
        gpu_unended_after = hfb.unended_columns(
            mesh,
            box,
            windows,
            solids,
            side=16,
            active_parts=gpu_active,
            opening_cell_coords=gpu_cells,
            part_cache=part_cache,
        )
        assert len(gpu_unended_after) == 0
        assert len(part_cache) == 0


def test_vram_conservative_stretch_filter_directed_rounding_and_grounded_chain() -> None:
    """Directed float32 rounding and grounded suspect-ray expansion preserve exact float64 parity."""
    import jax  # noqa: PLC0415

    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415

    # Directed rounding: exact integers stay exact; non-representable float64s round outward conservatively.
    real_gcol = np.array([0, 1, 2, 3], dtype=np.int32)
    real_lo = np.array([0.0, 10.0000003, 0.0, 0.0], dtype=np.float64)
    real_hi = np.array([50.0, 60.0 - 3e-7, 50.0, 100.0], dtype=np.float64)
    rg_d, rlo_d, rhi_d = hfg.pack_real_spans_conservative_f32(real_gcol, real_lo, real_hi, interpret=True)
    rlo_np = np.asarray(jax.device_get(rlo_d), dtype=np.float64)[:4]
    rhi_np = np.asarray(jax.device_get(rhi_d), dtype=np.float64)[:4]
    assert rlo_np[0] == 0.0
    assert rhi_np[0] == 50.0
    assert np.all(rlo_np >= real_lo)
    assert np.all(rhi_np <= real_hi)

    # 5 stretches across 4 rays (ray i -> col i):
    # ray 0: [0, 50] exact integer match covered by real[0]=[0, 50] -> DROPPED
    # ray 1: [10, 60] real_lo=10.0000003 > 10 -> MUST BE KEPT (borderline float64)
    # ray 2: [50.5, 100] (uncovered) + [0, 50] (covered, grounded) -> BOTH kept via suspect-ray expansion!
    # ray 3: [10, 10.5] short stretch (length 0.5 <= _SAME) -> DROPPED
    n_pad = 16
    st_ray = np.full(n_pad, hfg._SENTINEL_RAY, dtype=np.int32)
    st_high = np.zeros(n_pad, dtype=np.float32)
    st_low = np.zeros(n_pad, dtype=np.float32)
    st_ray[:5] = np.array([0, 1, 2, 2, 3], dtype=np.int32)
    st_high[:5] = np.array([50.0, 60.0, 100.0, 50.0, 10.5], dtype=np.float32)
    st_low[:5] = np.array([0.0, 10.0, 50.5, 0.0, 10.0], dtype=np.float32)
    gcol_of_ray = np.arange(16, dtype=np.int32)

    st_ray_d, st_high_d, st_low_d, gcol_d = jax.device_put((st_ray, st_high, st_low, gcol_of_ray))
    valid_d = jax.numpy.arange(n_pad, dtype=jax.numpy.int32) < np.int32(5)
    grounded_d = hfg._grounded_stretches_mask_gpu(st_ray_d, st_high_d, st_low_d, np.int32(5), np.float32(0.0))
    uncov_d = hfg._uncovered_mask_for_window_gpu(
        st_ray_d,
        st_high_d,
        st_low_d,
        grounded_d,
        gcol_d,
        rg_d,
        rlo_d,
        rhi_d,
        np.float32(0.0),
        np.float32(120.0),
        clip_window=False,
    )
    expanded_d = hfg._expand_suspect_ray_mask_gpu(st_ray_d, uncov_d, valid_d, cells_pad=16)

    grounded_np = np.asarray(jax.device_get(grounded_d), dtype=np.bool_)[:5]
    uncov_np = np.asarray(jax.device_get(uncov_d), dtype=np.bool_)[:5]
    expanded_np = np.asarray(jax.device_get(expanded_d), dtype=np.bool_)[:5]

    # Ray 0, 2 (both stretches in chain) are grounded; ray 1 (low=10) and ray 3 (low=10) are not grounded at bottom=0.
    np.testing.assert_array_equal(grounded_np, np.array([True, False, True, True, False]))
    # Among grounded stretches, ray 0 is covered -> False; ray 2 upper [50.5, 100] is uncovered -> True.
    np.testing.assert_array_equal(uncov_np, np.array([False, False, True, False, False]))
    # Suspect-ray expansion keeps BOTH stretches of ray 2 so CPU `_to_the_bottom` sees the full grounded chain!
    np.testing.assert_array_equal(expanded_np, np.array([False, False, True, True, False]))

    # Unclipped / opening_cells check (all valid stretches, no grounded filter):
    uncov_open_d = hfg._uncovered_mask_for_window_gpu(
        st_ray_d,
        st_high_d,
        st_low_d,
        valid_d,
        gcol_d,
        rg_d,
        rlo_d,
        rhi_d,
        np.float32(0.0),
        np.float32(120.0),
        clip_window=True,
    )
    uncov_open_np = np.asarray(jax.device_get(uncov_open_d), dtype=np.bool_)[:5]
    # Ray 0 exact-covered -> False; ray 1 borderline -> True; ray 2 upper -> True, lower -> False; ray 3 short -> False.
    np.testing.assert_array_equal(uncov_open_np, np.array([False, True, True, False, False]))


def test_quantize_z_f32_gpu_matches_float64_and_prevents_phantom_unended_columns() -> None:
    """Split int/frac `_quantize_z_f32_gpu` matches exact float64 `rint(-1000 * z)` and avoids tie-break inversions."""
    import jax  # noqa: PLC0415

    from mapgen.sim import _hullfield_gpu as hfg  # noqa: PLC0415
    from mapgen.sim import _hullfield_gpu_raster as hfgr  # noqa: PLC0415

    rng = np.random.default_rng(17)
    z_f32 = rng.uniform(-8192.0, 8192.0, size=65536).astype(np.float32)
    q_gpu = np.asarray(jax.device_get(hfgr._quantize_z_f32_gpu(jax.device_put(z_f32))), dtype=np.int32)
    q_ref = np.rint(z_f32.astype(np.float64) * float(-(10**hfb._TIE))).astype(np.int32)
    np.testing.assert_array_equal(q_gpu, q_ref)

    # Regression for thin brush straddling a `.0005` boundary where naive `float32(-1000) * z` tied `step=-1` with
    # `step=+1` (creating a phantom unended solid down to `bottom`), while exact float64 quantization closes it.
    z_bot = np.float32(687.9794921875)  # float32(-1000)*z_bot == -687980, exact float64 == -687979
    z_top = np.float32(687.9795532226562)  # exact float64 == -687980
    assert int(np.rint(np.float32(-1000.0) * z_bot)) == int(np.rint(np.float32(-1000.0) * z_top))
    assert int(np.rint(float(z_bot) * -1000.0)) != int(np.rint(float(z_top) * -1000.0))

    n_pad = 16
    rays = np.full(n_pad, hfg._SENTINEL_RAY, dtype=np.int32)
    heights = np.zeros(n_pad, dtype=np.float32)
    steps = np.zeros(n_pad, dtype=np.int32)
    faces = np.zeros(n_pad, dtype=np.int32)
    inner = np.zeros(n_pad, dtype=np.uint8)
    rays[:2] = 0
    heights[:2] = np.array([z_bot, z_top], dtype=np.float32)
    steps[:2] = np.array([-1, 1], dtype=np.int32)
    faces[:2] = np.array([0, 1], dtype=np.int32)

    rays_d, h_d, s_d, f_d, in_d = jax.device_put((rays, heights, steps, faces, inner))
    q_d = hfgr._quantize_z_f32_gpu(h_d)
    n_st_d, _st_ray, st_high, st_low, st_bot = hfg._sort_and_stretches_vram_gpu(
        rays_d, q_d, s_d, f_d, in_d, h_d, np.float32(-32.0)
    )
    n_st = int(n_st_d)
    assert n_st == 1
    assert int(np.asarray(jax.device_get(st_bot))[0]) == 0
    assert float(np.asarray(jax.device_get(st_high))[0]) == float(z_top)
    assert float(np.asarray(jax.device_get(st_low))[0]) == float(z_bot)
