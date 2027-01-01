"""The exact player box finds the ways that the 8-unit field misses, and no way through a wall."""

from __future__ import annotations

import copy
from typing import Any
from unittest import mock

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield, hullroutes
from mapgen.sim._boxwalk_gpu import (
    _compact_link_tris_gpu,
    _count_link_tris_gpu,
    _stand_many_gpu,
    box_walks_many_gpu,
    get_gpu_boxwalk_mesh,
)
from mapgen.sim.boxwalk import box_walks, box_walks_many
from mapgen.sim.hullfield import SAFE_DROP, STEP_HEIGHT
from mapgen.sim.map import SimArea, SimEdge, SimMap

Box = tuple[float, float, float, float, float, float]


def _box(  # noqa: PLR0917
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float
) -> list[list[tuple[float, float, float]]]:
    """The twelve triangles of a box."""
    p = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [[p[a], p[b], p[c]] for a, b, c, d in quads] + [[p[a], p[c], p[d]] for a, b, c, d in quads]


def _walks(*boxes: Box, rise: float = 0.0) -> bool:
    """From an area about (0, 0) to one about (100, 0), `rise` higher."""

    def area(x: float, z: float) -> np.ndarray:
        return np.array([(x - 20, -20, z), (x + 20, -20, z), (x + 20, 20, z), (x - 20, 20, z)], np.float64)

    return box_walks(np.array([t for box in boxes for t in _box(*box)], np.float64), area(0, 0), area(100, rise))


FLOOR: Box = (-200, -200, -16, 200, 200, 0)


def test_an_open_floor_is_walked_and_a_wall_across_it_is_not() -> None:
    assert _walks(FLOOR)
    assert not _walks(FLOOR, (50, -200, 0, 51, 200, 128))


@pytest.mark.parametrize(("width", "walks"), [(33.0, False), (34.0, True)])
def test_a_doorway_lets_the_box_through_only_if_it_is_as_wide_as_the_box(width: float, walks: bool) -> None:
    sides = [(50.0, -200.0, 0.0, 60.0, 0.0, 128.0), (50.0, width, 0.0, 60.0, 200.0, 128.0)]
    # The box moves in steps of 4 units, so the doorway starts at a place it can stand beside.
    shifted = [(x0, y0 + 3 - 20, z0, x1, y1 + 3 - 20, z1) for x0, y0, z0, x1, y1, z1 in sides]
    assert _walks(FLOOR, *shifted) == walks


@pytest.mark.parametrize(("height", "walks"), [(18.0, True), (19.0, False)])
def test_a_ledge_is_walked_up_only_if_it_is_a_step(height: float, walks: bool) -> None:
    assert _walks(FLOOR, (50, -200, 0, 200, 200, height), rise=height) == walks


@pytest.mark.parametrize(("height", "walks"), [(74.0, False), (75.0, True)])
def test_a_beam_is_passed_only_if_the_standing_box_fits_under_it(height: float, walks: bool) -> None:
    assert _walks(FLOOR, (50, -200, height, 60, 200, 200)) == walks


@pytest.mark.parametrize(("gap", "walks"), [(30.0, True), (40.0, False)])
def test_a_gap_in_the_floor_narrower_than_the_box_is_crossed(gap: float, walks: bool) -> None:
    left, right = (-200.0, -200.0, -900.0, 40.0, 200.0, 0.0), (40.0 + gap, -200.0, -900.0, 200.0, 200.0, 0.0)
    assert _walks(left, right) == walks


def test_a_deadly_drop_is_not_a_way() -> None:
    high: Box = (-200, -200, -400, 40, 200, 0)
    assert _walks(high, (40, -200, -420, 200, 200, -100), rise=-100)
    assert not _walks(high, (40, -200, -420, 200, 200, -390), rise=-390)


def _area(x: float, y: float, z: float, half: float = 20.0) -> np.ndarray:
    return np.array(
        [(x - half, y - half, z), (x + half, y - half, z), (x + half, y + half, z), (x - half, y + half, z)],
        np.float64,
    )


def _ramp_tris(
    x_span: tuple[float, float], y_span: tuple[float, float], z_span: tuple[float, float]
) -> list[list[tuple[float, float, float]]]:
    x0, x1 = x_span
    y0, y1 = y_span
    z0, z1 = z_span
    p00 = (x0, y0, z0)
    p10 = (x1, y0, z1)
    p11 = (x1, y1, z1)
    p01 = (x0, y1, z0)
    return [[p00, p10, p11], [p00, p11, p01]]


def test_gpu_boxwalk_matches_cpu_across_varied_geometry() -> None:
    """`box_walks_many_gpu(..., interpret=True)` has 0 decision diffs vs CPU `box_walks` across varied scenes."""
    scenarios: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, float]] = []

    # 1. Open floor (pass) & wall across floor (fail).
    scenarios.append(("open", np.array(_box(*FLOOR), np.float64), _area(0, 0, 0), _area(100, 0, 0), SAFE_DROP, np.inf))
    scenarios.append(
        (
            "wall",
            np.array(_box(*FLOOR) + _box(50, -200, 0, 51, 200, 128), np.float64),
            _area(0, 0, 0),
            _area(100, 0, 0),
            SAFE_DROP,
            np.inf,
        )
    )

    # 2. Doorways: 33.0 (fail) and 34.0 (pass).
    for width in (33.0, 34.0):
        sides = [(50.0, -200.0, 0.0, 60.0, 0.0, 128.0), (50.0, width, 0.0, 60.0, 200.0, 128.0)]
        shifted = [(x0, y0 + 3 - 20, z0, x1, y1 + 3 - 20, z1) for x0, y0, z0, x1, y1, z1 in sides]
        tris = np.array([t for b in (FLOOR, *shifted) for t in _box(*b)], np.float64)
        scenarios.append((f"door_{width}", tris, _area(0, 0, 0), _area(100, 0, 0), SAFE_DROP, np.inf))

    # 3. Ledges: 18.0 (pass), 19.0 (fail), and exact borderline 18.0002 (CPU fallback -> fail).
    for height in (18.0, 19.0, 18.0002):
        tris = np.array(_box(*FLOOR) + _box(50, -200, 0, 200, 200, height), np.float64)
        scenarios.append((f"ledge_{height}", tris, _area(0, 0, 0), _area(100, 0, height), SAFE_DROP, np.inf))

    # 4. Overhead beams: 74.0 (fail), 75.0 (pass), and borderline 74.9998 (CPU fallback).
    for height in (74.0, 75.0, 74.9998):
        tris = np.array(_box(*FLOOR) + _box(50, -200, height, 60, 200, 200), np.float64)
        scenarios.append((f"beam_{height}", tris, _area(0, 0, 0), _area(100, 0, 0), SAFE_DROP, np.inf))

    # 5. Narrow floor gaps: 30.0 (pass), 40.0 (fail).
    for gap in (30.0, 40.0):
        left = (-200.0, -200.0, -900.0, 40.0, 200.0, 0.0)
        right = (40.0 + gap, -200.0, -900.0, 200.0, 200.0, 0.0)
        tris = np.array(_box(*left) + _box(*right), np.float64)
        scenarios.append((f"gap_{gap}", tris, _area(0, 0, 0), _area(100, 0, 0), SAFE_DROP, np.inf))

    # 6. Tilted ramp (up and down, with finite `most_rise`).
    ramp_scene = np.array(
        _box(-200, -200, -16, 20, 200, 0)
        + _ramp_tris((20, 80), (-200, 200), (0, 40))
        + _box(80, -200, 24, 200, 200, 40),
        np.float64,
    )
    scenarios.append(("ramp_up", ramp_scene, _area(0, 0, 0), _area(100, 0, 40), SAFE_DROP, np.inf))
    scenarios.append(("ramp_up_capped", ramp_scene, _area(0, 0, 0), _area(100, 0, 40), SAFE_DROP, STEP_HEIGHT))
    scenarios.append(("ramp_down_capped", ramp_scene, _area(100, 0, 40), _area(0, 0, 0), SAFE_DROP, STEP_HEIGHT))

    # 7. Pillar blocking source centre so `places()` must fall back from `_NEAR` to `half`.
    pillar_scene = np.array(_box(*FLOOR) + _box(-12, -12, 0, 12, 12, 128), np.float64)
    scenarios.append(("pillar_center", pillar_scene, _area(0, 0, 0, half=40.0), _area(100, 0, 0), SAFE_DROP, np.inf))

    for name, tris, src, dst, most_fall, most_rise in scenarios:
        cpu = box_walks(tris, src, dst, most_fall=most_fall, most_rise=most_rise)
        gpu = bool(
            box_walks_many_gpu(
                tris,
                src[None, :, :],
                dst[None, :, :],
                most_fall=most_fall,
                most_rise=most_rise,
                interpret=True,
            )[0]
        )
        assert gpu == cpu, f"mismatch on scenario {name}: gpu={gpu}, cpu={cpu}"


def test_gpu_boxwalk_batched_zero_retrace_on_varying_link_counts() -> None:
    """After warmup, `box_walks_many_gpu` compiles 0 new JAX programs across varying link counts."""
    # Multi-lane scene with open lanes, walled lanes, and ledges at different Y offsets.
    boxes: list[Box] = [(-200, -400, -16, 200, 1600, 0)]
    sources_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    for k in range(20):
        y = k * 80.0
        if k % 3 == 1:
            boxes.append((45, y - 35, 0, 55, y + 35, 128))
        elif k % 3 == 2:
            boxes.append((45, y - 35, 0, 150, y + 35, 18.0))
        z_end = 18.0 if k % 3 == 2 else 0.0
        sources_all.append(_area(0, y, 0))
        targets_all.append(_area(100, y, z_end))

    tri_arr = np.array([t for b in boxes for t in _box(*b)], np.float64)
    verts = tri_arr.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    mesh = CollisionMesh(verts, faces)
    mt = hullfield.mesh_triangles(mesh)
    src_arr = np.stack(sources_all, axis=0)
    dst_arr = np.stack(targets_all, axis=0)

    # Verify full 20-link batch (spans >1 `_GPU_LINK_CHUNK = 16`) matches CPU 100%.
    gpu_all = box_walks_many_gpu(mt, src_arr, dst_arr, interpret=True)
    cpu_all = box_walks_many(mt, src_arr, dst_arr)
    np.testing.assert_array_equal(gpu_all, cpu_all)

    # Record compile counts after warmup across all 3 compiled functions.
    def _cache_size(fn: Any) -> int:
        return int(fn._cache_size())

    c_count = _cache_size(_count_link_tris_gpu)
    c_compact = _cache_size(_compact_link_tris_gpu)
    c_stand = _cache_size(_stand_many_gpu)

    # Run varying link counts (1, 3, 7, 17) — must trigger 0 new compiles and reuse cached VRAM mesh.
    mesh_before = get_gpu_boxwalk_mesh(mt, interpret=True)
    for n in (1, 3, 7, 17):
        res = box_walks_many_gpu(mt, src_arr[:n], dst_arr[:n], interpret=True)
        np.testing.assert_array_equal(res, cpu_all[:n])
    assert get_gpu_boxwalk_mesh(mt, interpret=True) is mesh_before
    assert _cache_size(_count_link_tris_gpu) == c_count
    assert _cache_size(_compact_link_tris_gpu) == c_compact
    assert _cache_size(_stand_many_gpu) == c_stand


def test_mesh_triangles_cached_and_shared_across_copy_and_tile_passes() -> None:
    """`mesh_triangles` caches lazily on `CollisionMesh`, preserves `_gpu_cache` on `copy.copy`, and shares tiles."""
    tri_arr = np.array(_box(*FLOOR), np.float64)
    verts = tri_arr.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    mesh = CollisionMesh(verts, faces)

    mt1 = hullfield.mesh_triangles(mesh)
    mt2 = hullfield.mesh_triangles(mesh)
    assert mt1 is mt2

    # Populate static GPU cache on `mt1`, then shallow-copy `mesh` (as `with_openings` does).
    mt1._gpu_cache["sentinel"] = object()
    copied = copy.copy(mesh)
    mt_copy = hullfield.mesh_triangles(copied)
    assert mt_copy.mesh is copied
    assert mt_copy._gpu_cache["sentinel"] is mt1._gpu_cache["sentinel"]
    assert hullfield.mesh_triangles(copied) is mt_copy

    # Verify CPU tile-field cache avoids re-rasterizing identical (box, span) tiles on a second pass.
    area_a = SimArea(
        id=1, center=(-64.0, 0.0, 0.0), corners=tuple(map(tuple, _area(-64, 0, 0))), attributes=0, place=""
    )
    area_b = SimArea(id=2, center=(64.0, 0.0, 0.0), corners=tuple(map(tuple, _area(64, 0, 0))), attributes=0, place="")
    sim = SimMap(
        map_name="tile_cache_test",
        nav_sha256="0" * 64,
        attacking_team=2,
        areas=(area_a, area_b),
        edges=(SimEdge(source=1, target=2, distance=128.0, seconds=1.0, kind="walk"),),
        visibility=np.ones((2, 1), dtype=np.uint8),
        stages=(),
    )
    with mock.patch.object(hullfield, "tile_hits", wraps=hullfield.tile_hits) as tile_hits_spy:
        blocked_1 = hullroutes.blocked_links(sim, mesh, exact=False, _top_level=False)
        first_calls = tile_hits_spy.call_count
        assert first_calls >= 1
        blocked_2 = hullroutes.blocked_links(sim, mesh, exact=False, _top_level=False)
        assert blocked_2 == blocked_1
        assert tile_hits_spy.call_count == first_calls
