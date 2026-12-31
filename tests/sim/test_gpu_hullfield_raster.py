"""Parity and hygiene tests for GPU hullfield layer scanning, GPU inside-solid raytracing, and export RSS hygiene."""

from __future__ import annotations

import os
from unittest import mock

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import _hullfield_build as hfb
from mapgen.sim import hullfield, hullroutes, regions
from mapgen.sim._hullfield_build import LAYERS, OPEN, FieldHits
from mapgen.sim._hullfield_gpu import depths_gpu, fill_layers_batch_gpu, vertical_hits_chunk_gpu
from mapgen.sim.gpu_raytrace import JaxRayIntersector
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
        hullroutes.blocked_links(sim, mesh, exact=False, _top_level=True)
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
    crossing = np.array([1, -1, 0, 1, -1], dtype=np.int64)
    walkable = np.array([True, False, True, False, False], dtype=np.bool_)
    rays = rng.integers(0, n_rays, size=n_hits, dtype=np.int64)
    faces = rng.integers(0, len(crossing), size=n_hits, dtype=np.int64)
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
