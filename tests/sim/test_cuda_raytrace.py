"""CPU unit tests and CUDA C++ syntax verification for `mapgen.sim._cuda_raytrace`."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import _INSIDE_DIRECTIONS, CollisionMesh, _merge, _merge_arrays
from mapgen.sim import _cuda_openings as cuda_openings
from mapgen.sim import _cuda_raytrace as cuda_raytrace
from mapgen.sim._cuda_raytrace_kernels import LBVH_BUILD_CUDA, RAYTRACE_CUDA

_CUDA_SHIM_HEADER = r"""
#include <cmath>
#include <cstdint>

#define __global__
#define __device__
#define __shared__
#define __forceinline__ inline
#define __restrict__ __restrict

struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; };
extern uint3 blockIdx;
extern dim3 blockDim;
extern uint3 threadIdx;

inline void __syncthreads() {}
inline void __threadfence() {}
inline int __clz(unsigned int x) { return x ? __builtin_clz(x) : 32; }
inline int __popc(unsigned int x) { return __builtin_popcount(x); }
inline unsigned int __ballot_sync(unsigned int, int pred) { return pred ? 1u : 0u; }
inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}
"""


@pytest.mark.parametrize(
    ("name", "source", "kernels"),
    [
        ("lbvh_build", LBVH_BUILD_CUDA, cuda_raytrace._LBVH_KERNELS),
        ("raytrace", RAYTRACE_CUDA, cuda_raytrace._RAYTRACE_KERNELS),
    ],
)
def test_cuda_kernels_syntax_and_exports(name: str, source: str, kernels: tuple[str, ...]) -> None:
    """All CUDA C++ kernels compile cleanly with `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`."""
    for kernel in kernels:
        assert f'extern "C" __global__ void {kernel}(' in source, f"Missing kernel {kernel} in {name}"
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not installed on host")
    proc = subprocess.run(
        [gxx, "-std=c++17", "-x", "c++", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-"],
        input=_CUDA_SHIM_HEADER + "\n" + source,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"g++ syntax check failed for {name}:\n{proc.stderr}"


def test_cuda_raytrace_available_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """`MAPGEN_CUDA_NVRTC=0`, `MAPGEN_SIM_DEVICE=cpu`, and `MAPGEN_GPU_RAYTRACE=0` disable CUDA raytracing."""
    monkeypatch.setenv("MAPGEN_CUDA_NVRTC", "0")
    assert cuda_raytrace.cuda_raytrace_available() is False

    monkeypatch.delenv("MAPGEN_CUDA_NVRTC", raising=False)
    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    assert cuda_raytrace.cuda_raytrace_available() is False

    monkeypatch.delenv("MAPGEN_SIM_DEVICE", raising=False)
    for falsy in ("0", "false", "off", "no"):
        monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", falsy)
        assert cuda_raytrace.cuda_raytrace_available() is False


def test_empty_cuda_ray_intersector_cpu_safe() -> None:
    """An empty `CudaRayIntersector` requires no GPU and matches `JaxRayIntersector` outputs."""
    intersector = cuda_raytrace.CudaRayIntersector(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64))
    assert intersector._empty is True
    assert intersector.bvh.num_faces == 0

    segs = np.array([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]], dtype=np.float64)
    vis, bord = intersector.visible_many(segs, return_borderline=True)
    assert vis.tolist() == [True]
    assert bord.tolist() == [False]

    pts = np.zeros((2, 2, 3), dtype=np.float64)
    pvis, pbord = intersector.pair_visible_many(pts, np.array([0]), np.array([1]))
    assert pvis.tolist() == [True]
    assert pbord.tolist() == [False]

    faces, fbord = intersector.intersects_first(
        np.zeros((2, 3), dtype=np.float64),
        np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        return_borderline=True,
    )
    assert faces.tolist() == [-1, -1]
    assert fbord.tolist() == [False, False]

    in_f, in_b = intersector.inside_solid_faces(
        np.zeros((2, 3), dtype=np.float64), _INSIDE_DIRECTIONS, return_borderline=True
    )
    assert in_f.tolist() == [-1, -1]
    assert in_b.tolist() == [False, False]

    grid_specs = [(np.array([0.0, 0.0], dtype=np.float32), 2, 3, 8.0, 10.0)]
    g_faces, g_bord = intersector.inside_solid_faces_grids(grid_specs, _INSIDE_DIRECTIONS)
    assert len(g_faces) == 1
    assert g_faces[0].tolist() == [-1] * 6
    assert len(g_bord) == 1
    assert len(g_bord[0]) == 0

    intersector.free()


def _unit_box_mesh() -> CollisionMesh:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [10.0, 10.0, 10.0],
            [0.0, 10.0, 10.0],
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
    return CollisionMesh(verts, faces)


def test_collision_mesh_fallback_when_cuda_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """With `MAPGEN_CUDA_NVRTC=0` and `MAPGEN_GPU_RAYTRACE=0`, `CollisionMesh` falls back cleanly to CPU Embree."""
    monkeypatch.setenv("MAPGEN_CUDA_NVRTC", "0")
    monkeypatch.setenv("MAPGEN_GPU_RAYTRACE", "0")
    mesh = _unit_box_mesh()
    assert mesh.visible([-5.0, 5.0, 5.0], [15.0, 5.0, 5.0]) is False
    assert mesh.visible([-5.0, 5.0, 15.0], [15.0, 5.0, 15.0]) is True

    pts = np.array([[[-5.0, 5.0, 5.0], [-5.0, 5.0, 15.0]], [[15.0, 5.0, 5.0], [15.0, 5.0, 15.0]]], dtype=np.float64)
    assert mesh.pair_visible_many(pts, [0], [1]).tolist() == [True]
    assert np.isclose(mesh.floor_below([[5.0, 5.0, 20.0]])[0], 10.0)
    assert mesh.inside_solid([[5.0, 5.0, 5.0], [20.0, 5.0, 5.0]]).tolist() == [True, False]


def test_collision_mesh_selects_cuda_intersector_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """When `cuda_raytrace_available()` is True, `CollisionMesh` uses `CudaRayIntersector`."""
    created: list[tuple[int, bool]] = []

    class _FakeCudaIntersector:
        _is_cuda_raytrace = True

        def __init__(self, vertices: Any, faces: Any, *, face_ids: Any = None) -> None:
            created.append((len(faces), face_ids is not None))
            self._empty = len(faces) == 0

        def inside_solid_faces_grids(self, specs: Any, directions: Any, **_: Any) -> tuple[list[Any], list[Any]]:
            return (
                [np.full(nx * ny, 7, dtype=np.int64) for _, nx, ny, _, _ in specs],
                [np.zeros(0, dtype=np.int64) for _ in specs],
            )

    monkeypatch.setattr(cuda_raytrace, "cuda_raytrace_available", lambda *_, **__: True)
    monkeypatch.setattr(cuda_raytrace, "CudaRayIntersector", _FakeCudaIntersector)
    monkeypatch.setattr(cuda_openings, "cuda_available", lambda: True)

    mesh = _unit_box_mesh()
    sight = mesh._get_gpu_intersector()
    inside = mesh._get_inside_gpu_intersector(clip=False)
    assert isinstance(sight, _FakeCudaIntersector)
    assert isinstance(inside, _FakeCudaIntersector)
    assert created == [(12, False), (12, True)]

    res = cuda_openings.inside_solid_faces_grids_cuda(
        inside,
        [(np.array([0.0, 0.0], dtype=np.float32), 2, 2, 8.0, 5.0)],
        _INSIDE_DIRECTIONS,
    )
    assert res is not None
    assert res[0][0].tolist() == [7, 7, 7, 7]


def test_merge_arrays_matches_merge_without_embree() -> None:
    """`_merge_arrays` produces identical `(vertices, faces)` to `_merge`."""
    v1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f1 = np.array([[0, 1, 2]], dtype=np.int64)
    v2 = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]], dtype=np.float64)
    f2 = np.array([[0, 1, 2]], dtype=np.int64)
    mv, mf = _merge_arrays([(v1, f1), (v2, f2)])
    merged = _merge([(v1, f1), (v2, f2)])
    assert np.array_equal(mv, merged.vertices)
    assert np.array_equal(mf, merged.faces)
