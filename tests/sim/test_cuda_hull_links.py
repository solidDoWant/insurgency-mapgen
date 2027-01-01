"""Tests for the native CUDA NVRTC hull-links loader, CPU fallback, and synthetic parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import _cuda_hull_links, borderledges, hullfield, hullroutes
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix


def _box_mesh(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> CollisionMesh:
    """Closed axis-aligned box with outward-facing triangles."""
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
            [0, 3, 2],  # bottom (-z)
            [4, 5, 6],
            [4, 6, 7],  # top (+z)
            [0, 1, 5],
            [0, 5, 4],  # south (-y)
            [2, 3, 7],
            [2, 7, 6],  # north (+y)
            [0, 4, 7],
            [0, 7, 3],  # west (-x)
            [1, 2, 6],
            [1, 6, 5],  # east (+x)
        ],
        dtype=np.int64,
    )
    n = len(faces)
    false = np.zeros(n, dtype=np.bool_)
    return CollisionMesh(verts, faces, false, false, false)


def _merge_meshes(*meshes: CollisionMesh) -> CollisionMesh:
    verts = []
    faces = []
    offset = 0
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + offset)
        offset += len(m.vertices)
    v = np.concatenate(verts, axis=0)
    f = np.concatenate(faces, axis=0)
    false = np.zeros(len(f), dtype=np.bool_)
    return CollisionMesh(v, f, false, false, false)


def _synthetic_scene() -> tuple[SimMap, CollisionMesh]:
    """Two walkable rooms connected by an open link and a wall-blocked link."""
    floor = _box_mesh((-128.0, -128.0, -16.0), (256.0, 256.0, 0.0))
    wall = _box_mesh((60.0, 80.0, 0.0), (68.0, 220.0, 128.0))
    mesh = _merge_meshes(floor, wall)

    def make_area(aid: int, cx: float, cy: float) -> SimArea:
        corners = (
            (cx - 24.0, cy - 24.0, 0.0),
            (cx + 24.0, cy - 24.0, 0.0),
            (cx + 24.0, cy + 24.0, 0.0),
            (cx - 24.0, cy + 24.0, 0.0),
        )
        return SimArea(id=aid, center=(cx, cy, 0.0), corners=corners, attributes=0, place=None)

    areas = (
        make_area(1, 0.0, 0.0),
        make_area(2, 128.0, 0.0),
        make_area(3, 0.0, 140.0),
        make_area(4, 128.0, 140.0),
    )
    edges = (
        SimEdge(source=1, target=2, kind="walk", distance=128.0, seconds=0.5),
        SimEdge(source=2, target=1, kind="walk", distance=128.0, seconds=0.5),
        SimEdge(source=3, target=4, kind="walk", distance=128.0, seconds=0.5),
        SimEdge(source=4, target=3, kind="walk", distance=128.0, seconds=0.5),
    )
    sim = SimMap(
        map_name="synthetic_cuda_test",
        nav_sha256="0" * 64,
        attacking_team=2,
        areas=areas,
        edges=edges,
        stages=(),
        visibility=visibility_matrix([a.id for a in areas], {}),
        doors=(),
    )
    return sim, mesh


def test_nvrtc_discovery_is_version_agnostic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Discovery finds both CUDA 12 and CUDA 13 libraries, prefers newer major versions, and skips builtins."""
    nv_dir = tmp_path / "nvidia" / "cuda_nvrtc" / "lib"
    nv_dir.mkdir(parents=True)
    lib12 = nv_dir / "libnvrtc.so.12"
    lib13 = nv_dir / "libnvrtc.so.13"
    builtins = nv_dir / "libnvrtc-builtins.so.13.0"
    for p in (lib12, lib13, builtins):
        p.write_bytes(b"stub")

    monkeypatch.setattr(_cuda_hull_links.sys, "path", [str(tmp_path)])
    monkeypatch.delenv("MAPGEN_NVRTC_PATH", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    found = _cuda_hull_links._discover_nvrtc_paths()
    names = [p.name for p in found if tmp_path in p.parents]
    assert "libnvrtc.so.13" in names
    assert "libnvrtc.so.12" in names
    assert "libnvrtc-builtins.so.13.0" not in names
    assert names.index("libnvrtc.so.13") < names.index("libnvrtc.so.12")


def test_cpu_fallback_env_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment overrides cleanly disable the CUDA hull-links backend."""
    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    assert not _cuda_hull_links.cuda_hull_links_available()

    monkeypatch.delenv("MAPGEN_SIM_DEVICE", raising=False)
    monkeypatch.setenv("MAPGEN_CUDA_HULL_LINKS", "0")
    assert not _cuda_hull_links.cuda_hull_links_available()


def test_blocked_links_cpu_fallback_synthetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """`blocked_links` produces exact results when CUDA is disabled on a synthetic wall scene."""
    monkeypatch.setenv("MAPGEN_CUDA_HULL_LINKS", "0")
    sim, mesh = _synthetic_scene()
    blocked = hullroutes.blocked_links(sim, mesh)
    assert (1, 2) not in blocked
    assert (2, 1) not in blocked
    assert (3, 4) in blocked
    assert (4, 3) in blocked


@pytest.mark.skipif(not _cuda_hull_links.cuda_hull_links_available(), reason="CUDA NVRTC device unavailable")
def test_cuda_hull_links_synthetic_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native CUDA NVRTC grids and walks match the CPU/JAX reference bit-for-bit on a synthetic scene."""
    sim, mesh = _synthetic_scene()
    monkeypatch.setenv("MAPGEN_CUDA_HULL_LINKS", "0")
    ref_blocked = hullroutes.blocked_links(sim, mesh)

    monkeypatch.setenv("MAPGEN_CUDA_HULL_LINKS", "1")
    cuda_blocked = hullroutes.blocked_links(sim, mesh)
    assert cuda_blocked == ref_blocked

    # Verify CudaFlatGrid buffers match reference HullField cells
    tris = hullfield.mesh_triangles(mesh)
    box = np.array([-64.0, -64.0, 192.0, 192.0], dtype=np.float64)
    z_span = (-32.0, 160.0)
    ref_field = hullfield.build_field(tris, box, z_span)
    cuda_grid = _cuda_hull_links.cuda_build_grids(tris, [(box, z_span)])[0]
    assert (cuda_grid.nx, cuda_grid.ny) == ref_field.floors.shape[:2]
    assert np.array_equal(cuda_grid.origin, ref_field.origin)

    # Verify borderledges._settled parity on CudaFlatGrid vs CPU HullField
    feet = np.array([[[0.0, 0.0, 4.0], [128.0, 0.0, 4.0], [64.0, 140.0, 4.0]]], dtype=np.float32)
    ref_settled = borderledges._settled([(ref_field.floors, ref_field.free, ref_field.origin)], feet)
    cuda_settled = borderledges._settled([cuda_grid], feet)
    assert np.array_equal(cuda_settled, ref_settled)


def test_borderledges_settled_dispatches_cuda_flat_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """`borderledges._settled` dispatches `CudaFlatGrid` inputs to `cuda_floors_at_jobs` without calling `len`."""
    fake_buf = _cuda_hull_links.CudaFlatBuffer(
        floors=None,  # ty: ignore[invalid-argument-type]
        free=None,  # ty: ignore[invalid-argument-type]
        total_cells=1,
    )
    fake_grid = _cuda_hull_links.CudaFlatGrid(
        buffer=fake_buf,
        origin=np.array([0.0, 0.0], dtype=np.float32),
        offset=0,
        nx=1,
        ny=1,
    )
    feet = np.array([[[10.0, 20.0, 5.0], [30.0, 40.0, 7.0]]], dtype=np.float32)
    expected_z = np.array([[12.5, -np.inf]], dtype=np.float32)
    monkeypatch.setattr(borderledges, "cuda_floors_at_jobs", lambda grids, pts: expected_z)
    settled = borderledges._settled([fake_grid], feet)
    assert np.array_equal(settled, np.array([[[10.0, 20.0, 12.5], [30.0, 40.0, 7.0]]], dtype=np.float32))
