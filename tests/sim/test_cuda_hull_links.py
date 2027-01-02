"""Tests for the native CUDA NVRTC hull-links loader, CPU fallback, and synthetic parity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import OPENING_CELL, CollisionMesh, Openings, _cell_keys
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


def test_pack_openings_csr_filters_clip_and_groups_cells() -> None:
    """`_pack_openings_csr` filters by `clip` and packs multi-row cells into sorted CSR arrays."""
    # Empty / None
    keys, offsets, low, high, mask = _cuda_hull_links._pack_openings_csr(None, clip=True)
    assert len(keys) == 0
    assert np.array_equal(offsets, np.array([0], dtype=np.int32))
    assert len(low) == len(high) == len(mask) == 0

    k0 = np.int64(1 * (1 << 32) + 2)
    k1 = np.int64(3 * (1 << 32) + 4)
    openings = Openings(
        keys=np.array([k0, k0, k0, k1], dtype=np.int64),
        low=np.array([10.0, 20.0, 50.0, 5.0], dtype=np.float32),
        high=np.array([30.0, 40.0, 80.0, 15.0], dtype=np.float32),
        mask=np.array([0b11, 0b100, 0b1, 0b1000], dtype=np.uint64),
        clip=np.array([True, False, True, True], dtype=np.bool_),
    )

    ck, co, cl, ch, cm = _cuda_hull_links._pack_openings_csr(openings, clip=True)
    assert np.array_equal(ck, np.array([k0, k1], dtype=np.int64))
    assert np.array_equal(co, np.array([0, 2, 3], dtype=np.int32))
    assert np.array_equal(cl, np.array([10.0, 50.0, 5.0], dtype=np.float32))
    assert np.array_equal(ch, np.array([30.0, 80.0, 15.0], dtype=np.float32))
    assert np.array_equal(cm, np.array([0b11, 0b1, 0b1000], dtype=np.uint64))

    vk, vo, vl, vh, vm = _cuda_hull_links._pack_openings_csr(openings, clip=False)
    assert np.array_equal(vk, np.array([k0], dtype=np.int64))
    assert np.array_equal(vo, np.array([0, 1], dtype=np.int32))
    assert np.array_equal(vl, np.array([20.0], dtype=np.float32))
    assert np.array_equal(vh, np.array([40.0], dtype=np.float32))
    assert np.array_equal(vm, np.array([0b100], dtype=np.uint64))


def test_compute_patched_layers_host_overflow_and_is_full() -> None:
    """`_compute_patched_layers_host` resolves `found > LAYERS` overflow and `is_full` on compacted rays only."""
    # Construct a minimal 1-box context with 5 stacked walkable floors on ray 3 and an empty is_full ray 7.
    floor_mesh = _box_mesh((-16.0, -16.0, -8.0), (64.0, 64.0, 0.0))
    tris = hullfield.mesh_triangles(floor_mesh)
    box = np.array([0.0, 0.0, 32.0, 32.0], dtype=np.float64)
    z_span = (-16.0, 500.0)
    origin, nx, ny = _cuda_hull_links._grid(box, _cuda_hull_links.CELL)

    # 5 walkable slabs at z = 400, 300, 200, 100, 0 (each 10u thick: entry at z, exit at z-10)
    # meta bits: (crossing + 1) | (walkable << 2) | (inner << 3)
    enter_walk = 2 | 4 | 8  # crossing=+1, walk=True, inner=True
    exit_nonwalk = 0 | 8  # crossing=-1, walk=False, inner=True
    hit_z = np.array([400.0, 390.0, 300.0, 290.0, 200.0, 190.0, 100.0, 90.0, 0.0, -10.0], dtype=np.float64)
    hit_face = np.arange(len(hit_z), dtype=np.int32)
    hit_meta = np.array([enter_walk, exit_nonwalk] * 5, dtype=np.uint8)

    data = _cuda_hull_links._CompactedPatchData(
        g_rays=np.array([3, 7], dtype=np.int32),
        flags=np.array([1, 1], dtype=np.uint8),
        is_full=np.array([0, 1], dtype=np.uint8),
        inside=np.array([0, 0], dtype=np.uint8),
        entered=np.array([0, 0], dtype=np.int32),
        hit_offsets=np.array([0, len(hit_z), len(hit_z)], dtype=np.int32),
        hit_z=hit_z,
        hit_face=hit_face,
        hit_meta=hit_meta,
        sh_offsets=None,
        sh_lo=None,
        sh_hi=None,
    )

    class _FakeCache:
        n_nw = 100

    bc = _cuda_hull_links._BatchCtx(
        rt=None,  # ty: ignore[invalid-argument-type]
        ctx_id=0,
        cache=_FakeCache(),  # ty: ignore[invalid-argument-type]
        triangles=tris,
        requests=[(box, z_span)],
        origins=np.array([origin], dtype=np.float64),
        nxs=np.array([nx], dtype=np.int32),
        nys=np.array([ny], dtype=np.int32),
        cell_offsets=np.array([0], dtype=np.int32),
        d_origins=None,  # ty: ignore[invalid-argument-type]
        d_nxs=None,  # ty: ignore[invalid-argument-type]
        d_nys=None,  # ty: ignore[invalid-argument-type]
        d_bounds=None,  # ty: ignore[invalid-argument-type]
        d_zspan=None,  # ty: ignore[invalid-argument-type]
        d_z_hi=None,  # ty: ignore[invalid-argument-type]
        d_cell_offsets=None,  # ty: ignore[invalid-argument-type]
        n_boxes=1,
        total_cells=nx * ny,
        cell=_cuda_hull_links.CELL,
    )

    floors, free = _cuda_hull_links._compute_patched_layers_host(bc, data)
    assert floors.shape == (2, _cuda_hull_links.LAYERS)
    assert free.shape == (2, _cuda_hull_links.LAYERS)
    # Without walked areas, the 4 highest floors (100, 200, 300, 400) are kept lowest-first.
    assert np.array_equal(floors[0], np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float32))
    assert np.all(free[0] > 0.0)
    # Ray 7 has no hits and is_full=1 -> floors[1, 0] == +inf.
    assert floors[1, 0] == np.inf
    assert np.all(floors[1, 1:] == -np.inf)


def test_patch_special_rays_host_compacted_no_full_batch_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_patch_special_rays_host` compacts flagged rays on GPU and never downloads/uploads full floors/free."""
    total_cells = 10_000
    patch_count = 2
    launched: list[str] = []
    dtoh_sizes: list[int] = []
    upload_sizes: list[int] = []

    class _FakeBuf:
        def __init__(self, nbytes: int, name: str = "") -> None:
            self.nbytes = nbytes
            self.ptr = id(self)
            self.name = name

    class _FakeRuntime:
        def alloc(self, nbytes: int, ctx_id: int | None = None) -> _FakeBuf:
            return _FakeBuf(nbytes)

        def zero(self, ctx_id: int, buf: _FakeBuf, nbytes: int | None = None) -> None:
            pass

        def launch(self, ctx_id: int, name: str, grid_x: int, block_x: int, *args: object) -> None:
            launched.append(name)

        def dtoh(self, ctx_id: int, src: _FakeBuf, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
            arr = np.zeros(shape, dtype=dtype)
            dtoh_sizes.append(arr.nbytes)
            if shape == (patch_count,) and dtype == np.int32:
                arr[:] = [10, 5000]
            return arr

        def upload(self, ctx_id: int, arr: np.ndarray) -> _FakeBuf:
            upload_sizes.append(arr.nbytes)
            return _FakeBuf(arr.nbytes)

        def sync(self, ctx_id: int) -> None:
            pass

    rt = _FakeRuntime()
    d_floors = _FakeBuf(total_cells * _cuda_hull_links.LAYERS * 4, "floors")
    d_free = _FakeBuf(total_cells * _cuda_hull_links.LAYERS * 4, "free")
    d_patch_flags = _FakeBuf(total_cells, "patch_flags")

    monkeypatch.setattr(
        _cuda_hull_links,
        "_exclusive_scan_i32",
        lambda _rt, _ctx, _in, n: (_FakeBuf((n + 1) * 4), 0),
    )
    monkeypatch.setattr(
        _cuda_hull_links,
        "_compute_patched_layers_host",
        lambda _bc, _data: (
            np.full((patch_count, _cuda_hull_links.LAYERS), -np.inf, np.float32),
            np.zeros((patch_count, _cuda_hull_links.LAYERS), np.float32),
        ),
    )

    bc = _cuda_hull_links._BatchCtx(
        rt=rt,  # ty: ignore[invalid-argument-type]
        ctx_id=1,
        cache=None,  # ty: ignore[invalid-argument-type]
        triangles=None,  # ty: ignore[invalid-argument-type]
        requests=[],
        origins=np.zeros((1, 2), dtype=np.float64),
        nxs=np.array([100], dtype=np.int32),
        nys=np.array([100], dtype=np.int32),
        cell_offsets=np.array([0], dtype=np.int32),
        d_origins=None,  # ty: ignore[invalid-argument-type]
        d_nxs=None,  # ty: ignore[invalid-argument-type]
        d_nys=None,  # ty: ignore[invalid-argument-type]
        d_bounds=None,  # ty: ignore[invalid-argument-type]
        d_zspan=None,  # ty: ignore[invalid-argument-type]
        d_z_hi=None,  # ty: ignore[invalid-argument-type]
        d_cell_offsets=None,  # ty: ignore[invalid-argument-type]
        n_boxes=1,
        total_cells=total_cells,
        cell=_cuda_hull_links.CELL,
    )
    buffers: dict[str, Any] = {
        "ray_offsets": _FakeBuf((total_cells + 1) * 4),
        "hit_z": _FakeBuf(400_000),
        "hit_face": _FakeBuf(200_000),
        "hit_meta": _FakeBuf(50_000),
        "is_full": _FakeBuf(total_cells),
        "inside_flags": _FakeBuf(total_cells),
        "ray_entered": _FakeBuf(total_cells * 4),
        "sh_ray_offsets": None,
        "sh_joined_counts": None,
        "sh_low": None,
        "sh_high": None,
    }

    _cuda_hull_links._patch_special_rays_host(
        bc,
        patch_count,
        d_patch_flags,  # ty: ignore[invalid-argument-type]
        buffers,
        d_floors=d_floors,  # ty: ignore[invalid-argument-type]
        d_free=d_free,  # ty: ignore[invalid-argument-type]
    )

    assert "compact_flagged_rays_kernel" in launched
    assert "scatter_patched_layers_kernel" in launched
    # Every single transfer is tiny (proportional to patch_count=2, never total_cells=10_000).
    assert max(dtoh_sizes) <= 64
    assert max(upload_sizes) == patch_count * _cuda_hull_links.LAYERS * 4


@pytest.mark.parametrize(
    ("pools_supported", "has_async_syms", "expect_async"),
    [(1, True, True), (0, True, False), (1, False, False)],
)
def test_cuda_runtime_async_allocator_selection_and_fallback(
    pools_supported: int,
    has_async_syms: bool,
    expect_async: bool,
) -> None:
    """`_CudaRuntime` uses `cuMemAllocAsync`/`cuMemFreeAsync` when supported and falls back safely otherwise."""
    calls: list[str] = []

    class _FakeFn:
        def __init__(self, name: str, impl: Any) -> None:
            self._name = name
            self._impl = impl
            self.argtypes: list[Any] = []
            self.restype: Any = None

        def __call__(self, *args: Any) -> int:
            calls.append(self._name)
            return int(self._impl(*args))

    class _FakeCuda:
        def __init__(self) -> None:
            self.cuInit = _FakeFn("cuInit", lambda _f: 0)
            self.cuDeviceGetCount = _FakeFn("cuDeviceGetCount", lambda p: (setattr(p._obj, "value", 1), 0)[1])
            self.cuDeviceGet = _FakeFn("cuDeviceGet", lambda p, _i: (setattr(p._obj, "value", 0), 0)[1])

            def _get_attr(p: Any, attr: int, _dev: Any) -> int:
                val = 8 if attr == 75 else 9 if attr == 76 else pools_supported
                p._obj.value = val
                return 0

            self.cuDeviceGetAttribute = _FakeFn("cuDeviceGetAttribute", _get_attr)
            self.cuCtxGetCurrent = _FakeFn("cuCtxGetCurrent", lambda p: (setattr(p._obj, "value", 0x1000), 0)[1])
            self.cuDevicePrimaryCtxRetain = _FakeFn(
                "cuDevicePrimaryCtxRetain", lambda p, _d: (setattr(p._obj, "value", 0x1000), 0)[1]
            )
            self.cuCtxPushCurrent_v2 = _FakeFn("cuCtxPushCurrent_v2", lambda _c: 0)
            self.cuCtxPopCurrent_v2 = _FakeFn("cuCtxPopCurrent_v2", lambda _p: 0)
            self.cuModuleLoadData = _FakeFn("cuModuleLoadData", lambda _m, _d: 0)
            self.cuModuleGetFunction = _FakeFn("cuModuleGetFunction", lambda _f, _m, _n: 0)
            self.cuMemAlloc_v2 = _FakeFn("cuMemAlloc_v2", lambda p, _s: (setattr(p._obj, "value", 0xBEEF), 0)[1])
            self.cuMemFree_v2 = _FakeFn("cuMemFree_v2", lambda _ptr: 0)
            if has_async_syms:
                self.cuMemAllocAsync = _FakeFn(
                    "cuMemAllocAsync", lambda p, _s, _st: (setattr(p._obj, "value", 0xCAFE), 0)[1]
                )
                self.cuMemFreeAsync = _FakeFn("cuMemFreeAsync", lambda _ptr, _st: 0)
            self.cuMemcpyHtoDAsync_v2 = _FakeFn("cuMemcpyHtoDAsync_v2", lambda *_a: 0)
            self.cuMemcpyDtoHAsync_v2 = _FakeFn("cuMemcpyDtoHAsync_v2", lambda *_a: 0)
            self.cuMemcpyDtoDAsync_v2 = _FakeFn("cuMemcpyDtoDAsync_v2", lambda *_a: 0)
            self.cuMemsetD8Async = _FakeFn("cuMemsetD8Async", lambda *_a: 0)
            self.cuStreamCreate = _FakeFn("cuStreamCreate", lambda p, _f: (setattr(p._obj, "value", 0x2000), 0)[1])
            self.cuStreamSynchronize = _FakeFn("cuStreamSynchronize", lambda _s: 0)
            self.cuLaunchKernel = _FakeFn("cuLaunchKernel", lambda *_a: 0)
            self.cuGetErrorString = _FakeFn("cuGetErrorString", lambda _e, _p: 0)

    class _FakeNvrtc:
        def __init__(self) -> None:
            self.nvrtcVersion = _FakeFn(
                "nvrtcVersion",
                lambda maj, min_: (setattr(maj._obj, "value", 12), setattr(min_._obj, "value", 4), 0)[2],
            )
            for name in (
                "nvrtcCreateProgram",
                "nvrtcDestroyProgram",
                "nvrtcCompileProgram",
                "nvrtcGetProgramLogSize",
                "nvrtcGetProgramLog",
                "nvrtcGetPTXSize",
                "nvrtcGetPTX",
                "nvrtcGetErrorString",
            ):
                setattr(self, name, _FakeFn(name, lambda *_a: 0))

    rt = _cuda_hull_links._CudaRuntime(
        _FakeCuda(),  # ty: ignore[invalid-argument-type]
        _FakeNvrtc(),  # ty: ignore[invalid-argument-type]
    )
    assert rt._use_async_alloc is expect_async

    with rt.context() as ctx_id:
        buf = rt.alloc(256, ctx_id=ctx_id)
        buf.free()

    if expect_async:
        assert "cuMemAllocAsync" in calls
        assert "cuMemFreeAsync" in calls
        assert "cuMemAlloc_v2" not in calls
        assert "cuMemFree_v2" not in calls
    else:
        assert "cuMemAlloc_v2" in calls
        assert "cuMemFree_v2" in calls
        assert "cuMemAllocAsync" not in calls
        assert "cuMemFreeAsync" not in calls


@pytest.mark.skipif(not _cuda_hull_links.cuda_hull_links_available(), reason="CUDA NVRTC device unavailable")
def test_cuda_hull_links_openings_and_overflow_parity() -> None:
    """Inline GPU `mesh.openings` and compacted overflow patching match CPU `hullfield.build_field` bit-for-bit."""
    # Stack 5 walkable slabs (triggers found > LAYERS overflow) + a solid ceiling with an opening interval.
    slabs = [_box_mesh((-32.0, -32.0, z - 8.0), (96.0, 96.0, z)) for z in (0.0, 80.0, 160.0, 240.0, 320.0)]
    mesh = _merge_meshes(*slabs)
    cell_xy = np.array([[0, 0], [1, 1]], dtype=np.int64)
    openings = Openings(
        keys=_cell_keys(cell_xy),
        low=np.array([10.0, 90.0], dtype=np.float32),
        high=np.array([70.0, 150.0], dtype=np.float32),
        mask=np.array([np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(1)], dtype=np.uint64),
        clip=np.array([True, True], dtype=np.bool_),
    )
    mesh.openings = openings

    tris = hullfield.mesh_triangles(mesh)
    box = np.array([0.0, 0.0, 32.0, 32.0], dtype=np.float64)
    z_span = (-16.0, 400.0)
    ref = hullfield.build_field(tris, box, z_span)
    cuda_grid = _cuda_hull_links.cuda_build_grids(tris, [(box, z_span)])[0]
    rt = _cuda_hull_links._get_runtime()
    assert rt is not None
    with _cuda_hull_links._LOCK, rt.context() as ctx_id:
        fl = rt.dtoh(ctx_id, cuda_grid.buffer.floors, (cuda_grid.nx, cuda_grid.ny, _cuda_hull_links.LAYERS), np.float32)
        fr = rt.dtoh(ctx_id, cuda_grid.buffer.free, (cuda_grid.nx, cuda_grid.ny, _cuda_hull_links.LAYERS), np.float32)
    assert OPENING_CELL == 8
    assert np.array_equal(fl, ref.floors)
    assert np.array_equal(fr, ref.free)
