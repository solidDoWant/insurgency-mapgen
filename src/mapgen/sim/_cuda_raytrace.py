"""Native CUDA C++ (NVRTC + Driver API) GPU LBVH construction and raytracing.

Builds a Karras-2012 Linear BVH (LBVH) completely in VRAM (Morton codes, 4-pass 8-bit GPU radix
sort, Karras radix tree, bottom-up atomic AABB refitting) and traces visibility, area-pair
visibility, closest-hit, and inside-solid queries natively on the GPU with inline exact IEEE-754
``double`` (``--fmad=false``) borderline re-verification for bit-exact CPU Embree parity and
near-zero CPU fallback.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from typing import Final, Literal, overload

import numpy as np
import numpy.typing as npt

from mapgen.sim._cuda_nvrtc import CudaModule, DeviceBuffer, compile_module, cuda_available, cuda_synchronize
from mapgen.sim._cuda_raytrace_kernels import LBVH_BUILD_CUDA, RAYTRACE_CUDA

# Segment endpoint inset matching `mapgen.geometry.collision._RAY_EPSILON`.
RAY_EPSILON: Final[float] = 0.01
# Conservative AABB inflation in world units to prevent float32 slab false-misses.
_AABB_PAD: Final[float] = 1e-3
# Chunk sizes chosen to keep per-call temporary VRAM well under 64 MiB.
CUDA_RAY_CHUNK: Final[int] = 262_144
CUDA_PAIR_CHUNK: Final[int] = 524_288
CUDA_SOLID_CHUNK: Final[int] = 524_288
_BLOCK_SIZE: Final[int] = 256
_TRACE_BLOCK_SIZE: Final[int] = 128

_GPU_RAYTRACE_ENV: Final = "MAPGEN_GPU_RAYTRACE"
_FALSY: Final = frozenset({"0", "false", "off", "no"})
_NVRTC_EXACT_OPTS: Final[tuple[str, ...]] = ("--fmad=false",)

_LBVH_KERNELS: Final[tuple[str, ...]] = (
    "compute_morton_kernel",
    "radix_histogram_kernel",
    "scan_block_kernel",
    "scan_add_kernel",
    "radix_scatter_kernel",
    "build_radix_tree_kernel",
    "refit_aabbs_kernel",
)
_RAYTRACE_KERNELS: Final[tuple[str, ...]] = (
    "pair_visible_kernel",
    "any_hit_kernel",
    "first_hit_kernel",
    "inside_solid_kernel",
    "inside_solid_grids_kernel",
)

_COMPILE_LOCK: Final = threading.Lock()
_MOD_CACHE: dict[str, CudaModule] = {}


def cuda_raytrace_available(environ: dict[str, str] | os._Environ[str] | None = None) -> bool:
    """Return ``True`` when native CUDA NVRTC raytracing is enabled and available on device 0."""
    env = os.environ if environ is None else environ
    if env.get(_GPU_RAYTRACE_ENV, "").strip().lower() in _FALSY:
        return False
    return cuda_available()


def _get_module(tag: str, source: str, kernels: Sequence[str]) -> CudaModule:
    cached = _MOD_CACHE.get(tag)
    if cached is not None:
        return cached
    with _COMPILE_LOCK:
        cached = _MOD_CACHE.get(tag)
        if cached is not None:
            return cached
        mod = compile_module(source, kernels, options=_NVRTC_EXACT_OPTS)
        _MOD_CACHE[tag] = mod
        return mod


def _grid_1d(n: int, block: int) -> int:
    return (n + block - 1) // block


def _gpu_exclusive_scan_u32(d_in: DeviceBuffer, d_out: DeviceBuffer, n: int, mod: CudaModule) -> None:
    """Hierarchical exclusive prefix sum over ``n`` ``uint32`` elements in VRAM."""
    if n <= 0:
        return
    num_blocks = _grid_1d(n, _BLOCK_SIZE)
    if num_blocks == 1:
        mod["scan_block_kernel"].launch(1, _BLOCK_SIZE, d_in, d_out, DeviceBuffer(0), np.int32(n))
        return
    d_sums = DeviceBuffer(num_blocks * 4)
    d_sums_scanned = DeviceBuffer(num_blocks * 4)
    try:
        mod["scan_block_kernel"].launch(num_blocks, _BLOCK_SIZE, d_in, d_out, d_sums, np.int32(n))
        _gpu_exclusive_scan_u32(d_sums, d_sums_scanned, num_blocks, mod)
        mod["scan_add_kernel"].launch(num_blocks, _BLOCK_SIZE, d_out, d_sums_scanned, np.int32(n))
    finally:
        d_sums.free()
        d_sums_scanned.free()


def _gpu_radix_sort_pairs(
    d_keys_a: DeviceBuffer,
    d_vals_a: DeviceBuffer,
    d_keys_b: DeviceBuffer,
    d_vals_b: DeviceBuffer,
    *,
    n: int,
    mod: CudaModule,
) -> tuple[DeviceBuffer, DeviceBuffer]:
    """4-pass 8-bit stable GPU radix sort of ``(uint32, int32)`` pairs in VRAM."""
    num_blocks = _grid_1d(n, _BLOCK_SIZE)
    hist_len = 256 * num_blocks
    d_hist = DeviceBuffer(hist_len * 4)
    d_hist_scan = DeviceBuffer(hist_len * 4)
    k_in, v_in = d_keys_a, d_vals_a
    k_out, v_out = d_keys_b, d_vals_b
    try:
        for shift in (0, 8, 16, 24):
            mod["radix_histogram_kernel"].launch(
                num_blocks,
                _BLOCK_SIZE,
                k_in,
                np.int32(n),
                np.int32(shift),
                np.int32(num_blocks),
                d_hist,
            )
            _gpu_exclusive_scan_u32(d_hist, d_hist_scan, hist_len, mod)
            mod["radix_scatter_kernel"].launch(
                num_blocks,
                _BLOCK_SIZE,
                k_in,
                v_in,
                d_hist_scan,
                np.int32(n),
                np.int32(shift),
                np.int32(num_blocks),
                k_out,
                v_out,
            )
            k_in, k_out = k_out, k_in
            v_in, v_out = v_out, v_in
    finally:
        d_hist.free()
        d_hist_scan.free()
    return k_in, v_in


class CudaBVH:
    """Device-resident Karras-2012 LBVH built completely in VRAM via NVRTC."""

    def __init__(
        self,
        *,
        origin: npt.NDArray[np.float64],
        world_min: npt.NDArray[np.float64],
        world_max: npt.NDArray[np.float64],
        num_faces: int,
        d_verts_f64: DeviceBuffer,
        d_faces: DeviceBuffer,
        d_bmin: DeviceBuffer,
        d_bmax: DeviceBuffer,
        d_left: DeviceBuffer,
        d_right: DeviceBuffer,
        d_leaf_v0: DeviceBuffer,
        d_leaf_e1: DeviceBuffer,
        d_leaf_e2: DeviceBuffer,
        d_leaf_face_ids: DeviceBuffer,
        d_sorted_tri: DeviceBuffer,
    ) -> None:
        self.origin = origin
        self.world_min = world_min
        self.world_max = world_max
        self.num_faces = num_faces
        self.n_internal = max(0, num_faces - 1)
        self.d_verts_f64 = d_verts_f64
        self.d_faces = d_faces
        self.d_bmin = d_bmin
        self.d_bmax = d_bmax
        self.d_left = d_left
        self.d_right = d_right
        self.d_leaf_v0 = d_leaf_v0
        self.d_leaf_e1 = d_leaf_e1
        self.d_leaf_e2 = d_leaf_e2
        self.d_leaf_face_ids = d_leaf_face_ids
        self.d_sorted_tri = d_sorted_tri

    @classmethod
    def _empty_bvh(cls) -> CudaBVH:
        zero3 = np.zeros(3, dtype=np.float64)
        return cls(
            origin=zero3,
            world_min=zero3,
            world_max=zero3,
            num_faces=0,
            d_verts_f64=DeviceBuffer(0),
            d_faces=DeviceBuffer(0),
            d_bmin=DeviceBuffer(0),
            d_bmax=DeviceBuffer(0),
            d_left=DeviceBuffer(0),
            d_right=DeviceBuffer(0),
            d_leaf_v0=DeviceBuffer(0),
            d_leaf_e1=DeviceBuffer(0),
            d_leaf_e2=DeviceBuffer(0),
            d_leaf_face_ids=DeviceBuffer(0),
            d_sorted_tri=DeviceBuffer(0),
        )

    @classmethod
    def build(
        cls,
        vertices: npt.ArrayLike,
        faces: npt.ArrayLike,
        *,
        face_ids: npt.ArrayLike | None = None,
    ) -> CudaBVH:
        """Upload mesh geometry and build the Karras-2012 LBVH completely in VRAM."""
        verts_f64 = np.ascontiguousarray(np.asarray(vertices, dtype=np.float64).reshape(-1, 3))
        faces_i32 = np.ascontiguousarray(np.asarray(faces, dtype=np.int32).reshape(-1, 3))
        num_faces = len(faces_i32)
        if num_faces == 0:
            return cls._empty_bvh()

        # Compute mesh midpoint and scene bounds in float64 on host (O(V), <1 ms).
        world_min = verts_f64.min(axis=0)
        world_max = verts_f64.max(axis=0)
        origin = 0.5 * (world_min + world_max)
        verts_f32 = np.ascontiguousarray((verts_f64 - origin[None, :]).astype(np.float32))
        smin = verts_f32.min(axis=0)
        ext = verts_f32.max(axis=0) - smin
        inv_ext = np.where(ext > np.float32(1e-12), np.float32(1.0) / np.where(ext > np.float32(1e-12), ext, 1.0), 0.0)

        mod = _get_module("lbvh_build", LBVH_BUILD_CUDA, _LBVH_KERNELS)
        n_internal = num_faces - 1
        num_nodes = 2 * num_faces - 1

        d_verts_f64 = DeviceBuffer.from_array(verts_f64)
        d_verts_f32 = DeviceBuffer.from_array(verts_f32)
        d_faces = DeviceBuffer.from_array(faces_i32)
        d_face_ids_in = (
            DeviceBuffer.from_array(np.ascontiguousarray(face_ids, dtype=np.int32).reshape(-1))
            if face_ids is not None
            else DeviceBuffer(0)
        )
        d_bmin, d_bmax = DeviceBuffer(num_nodes * 3 * 4), DeviceBuffer(num_nodes * 3 * 4)
        d_left, d_right = DeviceBuffer(max(n_internal, 1) * 4), DeviceBuffer(max(n_internal, 1) * 4)
        d_leaf_v0 = DeviceBuffer(num_faces * 3 * 4)
        d_leaf_e1 = DeviceBuffer(num_faces * 3 * 4)
        d_leaf_e2 = DeviceBuffer(num_faces * 3 * 4)
        d_leaf_face_ids = DeviceBuffer(num_faces * 4)
        d_morton_a, d_morton_b = DeviceBuffer(num_faces * 4), DeviceBuffer(num_faces * 4)
        d_tri_a, d_tri_b = DeviceBuffer(num_faces * 4), DeviceBuffer(num_faces * 4)
        d_parent = DeviceBuffer(num_nodes * 4)
        d_visited = DeviceBuffer.zeros(max(n_internal, 1) * 4)
        d_sorted_tri: DeviceBuffer | None = None
        try:
            grid_f = _grid_1d(num_faces, _BLOCK_SIZE)
            mod["compute_morton_kernel"].launch(
                grid_f,
                _BLOCK_SIZE,
                d_verts_f32,
                d_faces,
                np.int32(num_faces),
                np.float32(smin[0]),
                np.float32(smin[1]),
                np.float32(smin[2]),
                np.float32(inv_ext[0]),
                np.float32(inv_ext[1]),
                np.float32(inv_ext[2]),
                d_morton_a,
                d_tri_a,
            )
            if num_faces > 1:
                d_sorted_morton, d_sorted_tri = _gpu_radix_sort_pairs(
                    d_morton_a, d_tri_a, d_morton_b, d_tri_b, n=num_faces, mod=mod
                )
                mod["build_radix_tree_kernel"].launch(
                    _grid_1d(n_internal, _BLOCK_SIZE),
                    _BLOCK_SIZE,
                    d_sorted_morton,
                    np.int32(num_faces),
                    d_left,
                    d_right,
                    d_parent,
                )
            else:
                d_sorted_tri = d_tri_a
            mod["refit_aabbs_kernel"].launch(
                grid_f,
                _BLOCK_SIZE,
                d_verts_f32,
                d_faces,
                d_face_ids_in,
                d_sorted_tri,
                d_left,
                d_right,
                d_parent,
                np.int32(num_faces),
                np.float32(_AABB_PAD),
                d_visited,
                d_bmin,
                d_bmax,
                d_leaf_v0,
                d_leaf_e1,
                d_leaf_e2,
                d_leaf_face_ids,
            )
            cuda_synchronize()
        except Exception:
            for buf in (
                d_verts_f64,
                d_faces,
                d_bmin,
                d_bmax,
                d_left,
                d_right,
                d_leaf_v0,
                d_leaf_e1,
                d_leaf_e2,
                d_leaf_face_ids,
                d_tri_a,
                d_tri_b,
            ):
                buf.free()
            raise
        finally:
            for buf in (d_verts_f32, d_face_ids_in, d_morton_a, d_morton_b, d_parent, d_visited):
                buf.free()
            (d_tri_b if d_sorted_tri is d_tri_a else d_tri_a).free()

        assert d_sorted_tri is not None
        return cls(
            origin=origin,
            world_min=world_min,
            world_max=world_max,
            num_faces=num_faces,
            d_verts_f64=d_verts_f64,
            d_faces=d_faces,
            d_bmin=d_bmin,
            d_bmax=d_bmax,
            d_left=d_left,
            d_right=d_right,
            d_leaf_v0=d_leaf_v0,
            d_leaf_e1=d_leaf_e1,
            d_leaf_e2=d_leaf_e2,
            d_leaf_face_ids=d_leaf_face_ids,
            d_sorted_tri=d_sorted_tri,
        )

    def free(self) -> None:
        """Release all GPU allocations owned by this BVH (idempotent)."""
        for buf in (
            self.d_verts_f64,
            self.d_faces,
            self.d_bmin,
            self.d_bmax,
            self.d_left,
            self.d_right,
            self.d_leaf_v0,
            self.d_leaf_e1,
            self.d_leaf_e2,
            self.d_leaf_face_ids,
            self.d_sorted_tri,
        ):
            buf.free()

    def __enter__(self) -> CudaBVH:
        return self

    def __exit__(self, *_: object) -> None:
        self.free()


class CudaRayIntersector:
    """Device-resident native CUDA C++ BVH raytracer with API parity to :class:`JaxRayIntersector`."""

    _is_cuda_raytrace: Final[bool] = True

    def __init__(
        self,
        vertices: npt.ArrayLike,
        faces: npt.ArrayLike,
        *,
        face_ids: npt.ArrayLike | None = None,
    ) -> None:
        self._bvh = CudaBVH.build(vertices, faces, face_ids=face_ids)
        self._empty = self._bvh.num_faces == 0

    @property
    def bvh(self) -> CudaBVH:
        """The underlying device-resident :class:`CudaBVH`."""
        return self._bvh

    def free(self) -> None:
        """Release GPU memory held by the BVH."""
        self._bvh.free()

    @overload
    def visible_many(
        self,
        segments: npt.ArrayLike,
        *,
        chunk_size: int = CUDA_RAY_CHUNK,
        return_borderline: Literal[False] = False,
    ) -> npt.NDArray[np.bool_]: ...

    @overload
    def visible_many(
        self,
        segments: npt.ArrayLike,
        *,
        chunk_size: int = CUDA_RAY_CHUNK,
        return_borderline: Literal[True],
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]: ...

    def visible_many(
        self,
        segments: npt.ArrayLike,
        *,
        chunk_size: int = CUDA_RAY_CHUNK,
        return_borderline: bool = False,
    ) -> npt.NDArray[np.bool_] | tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """For N segments ``(N, 2, 3)``, return whether each segment is clear of the mesh."""
        pairs = np.ascontiguousarray(np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3))
        count = len(pairs)
        result = np.ones(count, dtype=np.bool_)
        border = np.zeros(count, dtype=np.bool_)
        if self._empty or count == 0:
            return (result, border) if return_borderline else result

        mod = _get_module("raytrace", RAYTRACE_CUDA, _RAYTRACE_KERNELS)
        kernel = mod["any_hit_kernel"]
        b = self._bvh
        step = max(1, int(chunk_size))
        ox, oy, oz = float(b.origin[0]), float(b.origin[1]), float(b.origin[2])

        for first in range(0, count, step):
            n = min(step, count - first)
            d_seg = DeviceBuffer.from_array(pairs[first : first + n])
            d_vis = DeviceBuffer(n)
            d_bord = DeviceBuffer(n)
            try:
                kernel.launch(
                    _grid_1d(n, _TRACE_BLOCK_SIZE),
                    _TRACE_BLOCK_SIZE,
                    b.d_bmin,
                    b.d_bmax,
                    b.d_left,
                    b.d_right,
                    b.d_leaf_v0,
                    b.d_leaf_e1,
                    b.d_leaf_e2,
                    b.d_sorted_tri,
                    b.d_verts_f64,
                    b.d_faces,
                    np.int32(b.n_internal),
                    np.float64(ox),
                    np.float64(oy),
                    np.float64(oz),
                    d_seg,
                    np.int32(n),
                    np.float64(RAY_EPSILON),
                    d_vis,
                    d_bord,
                )
                cuda_synchronize()
                result[first : first + n] = d_vis.to_array(np.uint8, (n,)) != 0
                if return_borderline:
                    border[first : first + n] = d_bord.to_array(np.uint8, (n,)) != 0
            finally:
                d_seg.free()
                d_vis.free()
                d_bord.free()

        return (result, border) if return_borderline else result

    def pair_visible_many(
        self,
        points: npt.ArrayLike,
        src_idx: npt.ArrayLike,
        dst_idx: npt.ArrayLike,
        *,
        chunk_size: int = CUDA_PAIR_CHUNK,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """Evaluate area-pair visibility in a single fused kernel (1 thread per pair, early-out on clear)."""
        pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
        src = np.ascontiguousarray(np.asarray(src_idx, dtype=np.int32).reshape(-1))
        dst = np.ascontiguousarray(np.asarray(dst_idx, dtype=np.int32).reshape(-1))
        num_pairs = len(src)
        if num_pairs == 0:
            return np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.bool_)
        if self._empty:
            return np.ones(num_pairs, dtype=np.bool_), np.zeros(num_pairs, dtype=np.bool_)

        samples = int(pts.shape[1])
        mod = _get_module("raytrace", RAYTRACE_CUDA, _RAYTRACE_KERNELS)
        kernel = mod["pair_visible_kernel"]
        b = self._bvh
        ox, oy, oz = float(b.origin[0]), float(b.origin[1]), float(b.origin[2])

        visible = np.zeros(num_pairs, dtype=np.bool_)
        border = np.zeros(num_pairs, dtype=np.bool_)
        step = max(1, int(chunk_size))

        d_pts = DeviceBuffer.from_array(pts)
        try:
            for first in range(0, num_pairs, step):
                n = min(step, num_pairs - first)
                d_src = DeviceBuffer.from_array(src[first : first + n])
                d_dst = DeviceBuffer.from_array(dst[first : first + n])
                d_vis = DeviceBuffer(n)
                d_bord = DeviceBuffer(n)
                try:
                    kernel.launch(
                        _grid_1d(n, _TRACE_BLOCK_SIZE),
                        _TRACE_BLOCK_SIZE,
                        b.d_bmin,
                        b.d_bmax,
                        b.d_left,
                        b.d_right,
                        b.d_leaf_v0,
                        b.d_leaf_e1,
                        b.d_leaf_e2,
                        b.d_sorted_tri,
                        b.d_verts_f64,
                        b.d_faces,
                        np.int32(b.n_internal),
                        np.float64(ox),
                        np.float64(oy),
                        np.float64(oz),
                        d_pts,
                        d_src,
                        d_dst,
                        np.int32(n),
                        np.int32(samples),
                        np.float64(RAY_EPSILON),
                        d_vis,
                        d_bord,
                    )
                    cuda_synchronize()
                    visible[first : first + n] = d_vis.to_array(np.uint8, (n,)) != 0
                    border[first : first + n] = d_bord.to_array(np.uint8, (n,)) != 0
                finally:
                    d_src.free()
                    d_dst.free()
                    d_vis.free()
                    d_bord.free()
        finally:
            d_pts.free()

        return visible, border

    @overload
    def intersects_first(
        self,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_dist: float = 1e30,
        chunk_size: int = CUDA_RAY_CHUNK,
        return_borderline: Literal[False] = False,
    ) -> npt.NDArray[np.int64]: ...

    @overload
    def intersects_first(
        self,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_dist: float = 1e30,
        chunk_size: int = CUDA_RAY_CHUNK,
        return_borderline: Literal[True],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]: ...

    def intersects_first(
        self,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_dist: float = 1e30,
        chunk_size: int = CUDA_RAY_CHUNK,
        return_borderline: bool = False,
    ) -> npt.NDArray[np.int64] | tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """For N rays ``(origins, directions)``, return the first hit face index or ``-1``."""
        orig = np.ascontiguousarray(np.asarray(origins, dtype=np.float64).reshape(-1, 3))
        dirs = np.ascontiguousarray(np.asarray(directions, dtype=np.float64).reshape(-1, 3))
        count = len(orig)
        result = np.full(count, -1, dtype=np.int64)
        border = np.zeros(count, dtype=np.bool_)
        if self._empty or count == 0:
            return (result, border) if return_borderline else result

        mod = _get_module("raytrace", RAYTRACE_CUDA, _RAYTRACE_KERNELS)
        kernel = mod["first_hit_kernel"]
        b = self._bvh
        ox, oy, oz = float(b.origin[0]), float(b.origin[1]), float(b.origin[2])
        step = max(1, int(chunk_size))

        for first in range(0, count, step):
            n = min(step, count - first)
            d_orig = DeviceBuffer.from_array(orig[first : first + n])
            d_dirs = DeviceBuffer.from_array(dirs[first : first + n])
            d_face = DeviceBuffer(n * 4)
            d_bord = DeviceBuffer(n)
            try:
                kernel.launch(
                    _grid_1d(n, _TRACE_BLOCK_SIZE),
                    _TRACE_BLOCK_SIZE,
                    b.d_bmin,
                    b.d_bmax,
                    b.d_left,
                    b.d_right,
                    b.d_leaf_v0,
                    b.d_leaf_e1,
                    b.d_leaf_e2,
                    b.d_leaf_face_ids,
                    b.d_sorted_tri,
                    b.d_verts_f64,
                    b.d_faces,
                    np.int32(b.n_internal),
                    np.float64(ox),
                    np.float64(oy),
                    np.float64(oz),
                    d_orig,
                    d_dirs,
                    np.int32(n),
                    np.float64(max_dist),
                    d_face,
                    d_bord,
                )
                cuda_synchronize()
                result[first : first + n] = d_face.to_array(np.int32, (n,)).astype(np.int64)
                if return_borderline:
                    border[first : first + n] = d_bord.to_array(np.uint8, (n,)) != 0
            finally:
                d_orig.free()
                d_dirs.free()
                d_face.free()
                d_bord.free()

        return (result, border) if return_borderline else result

    @overload
    def inside_solid_faces(
        self,
        points: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
        chunk_size: int = CUDA_SOLID_CHUNK,
        return_borderline: Literal[False] = False,
    ) -> npt.NDArray[np.int64]: ...

    @overload
    def inside_solid_faces(
        self,
        points: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
        chunk_size: int = CUDA_SOLID_CHUNK,
        return_borderline: Literal[True],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]: ...

    def inside_solid_faces(
        self,
        points: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
        chunk_size: int = CUDA_SOLID_CHUNK,
        return_borderline: bool = False,
    ) -> npt.NDArray[np.int64] | tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """For N points ``(N, 3)``, return the face index through which direction 0 leaves the solid, or ``-1``."""
        pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
        count = len(pts)
        result = np.full(count, -1, dtype=np.int64)
        border = np.zeros(count, dtype=np.bool_)
        if self._empty or count == 0:
            return (result, border) if return_borderline else result

        dirs_arr = np.asarray(directions, dtype=np.float64).reshape(2, 3)
        dirs_norm = dirs_arr / np.linalg.norm(dirs_arr, axis=1, keepdims=True)
        d0x, d0y, d0z = float(dirs_norm[0, 0]), float(dirs_norm[0, 1]), float(dirs_norm[0, 2])
        d1x, d1y, d1z = float(dirs_norm[1, 0]), float(dirs_norm[1, 1]), float(dirs_norm[1, 2])

        mod = _get_module("raytrace", RAYTRACE_CUDA, _RAYTRACE_KERNELS)
        kernel = mod["inside_solid_kernel"]
        b = self._bvh
        ox, oy, oz = float(b.origin[0]), float(b.origin[1]), float(b.origin[2])
        step = max(1, int(chunk_size))

        for first in range(0, count, step):
            n = min(step, count - first)
            d_pts = DeviceBuffer.from_array(pts[first : first + n])
            d_face = DeviceBuffer(n * 4)
            d_bord = DeviceBuffer(n)
            try:
                kernel.launch(
                    _grid_1d(n, _TRACE_BLOCK_SIZE),
                    _TRACE_BLOCK_SIZE,
                    b.d_bmin,
                    b.d_bmax,
                    b.d_left,
                    b.d_right,
                    b.d_leaf_v0,
                    b.d_leaf_e1,
                    b.d_leaf_e2,
                    b.d_leaf_face_ids,
                    b.d_sorted_tri,
                    b.d_verts_f64,
                    b.d_faces,
                    np.int32(b.n_internal),
                    np.float64(ox),
                    np.float64(oy),
                    np.float64(oz),
                    d_pts,
                    np.int32(n),
                    np.float64(d0x),
                    np.float64(d0y),
                    np.float64(d0z),
                    np.float64(d1x),
                    np.float64(d1y),
                    np.float64(d1z),
                    np.float64(touching),
                    np.int32(most_touching),
                    d_face,
                    d_bord,
                )
                cuda_synchronize()
                result[first : first + n] = d_face.to_array(np.int32, (n,)).astype(np.int64)
                if return_borderline:
                    border[first : first + n] = d_bord.to_array(np.uint8, (n,)) != 0
            finally:
                d_pts.free()
                d_face.free()
                d_bord.free()

        return (result, border) if return_borderline else result

    def _pack_active_grids(
        self,
        specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
        touching: float,
    ) -> tuple[list[int], list[int], list[int], list[int], list[float], list[float], list[float], list[float], int]:
        bvh_lo, bvh_hi = self._bvh.world_min, self._bvh.world_max
        active_ids: list[int] = []
        starts_l: list[int] = []
        ny_l: list[int] = []
        counts_l: list[int] = []
        ox_l: list[float] = []
        oy_l: list[float] = []
        oz_l: list[float] = []
        cell_l: list[float] = []
        total_pts = 0
        pad = float(touching) + _AABB_PAD
        for idx, (origin, nx, ny, cell, top) in enumerate(specs):
            cnt = nx * ny
            if cnt == 0:
                continue
            gx0, gy0 = float(origin[0]), float(origin[1])
            gx1, gy1 = gx0 + (nx - 1) * float(cell), gy0 + (ny - 1) * float(cell)
            if (
                gx1 < bvh_lo[0] - pad
                or gx0 > bvh_hi[0] + pad
                or gy1 < bvh_lo[1] - pad
                or gy0 > bvh_hi[1] + pad
                or top < bvh_lo[2] - pad
                or top > bvh_hi[2] + pad
            ):
                continue
            active_ids.append(idx)
            starts_l.append(total_pts)
            ny_l.append(ny)
            counts_l.append(cnt)
            ox_l.append(gx0)
            oy_l.append(gy0)
            oz_l.append(float(top))
            cell_l.append(float(cell))
            total_pts += cnt
        return active_ids, starts_l, ny_l, counts_l, ox_l, oy_l, oz_l, cell_l, total_pts

    def inside_solid_faces_grids(
        self,
        specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
    ) -> tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.int64]]]:
        """Evaluate ``inside_solid_faces`` across 2D grid specs with GPU-native point generation."""
        out_faces: list[npt.NDArray[np.int64]] = [np.full(nx * ny, -1, dtype=np.int64) for _, nx, ny, _, _ in specs]
        empty_idx = np.zeros(0, dtype=np.int64)
        out_border: list[npt.NDArray[np.int64]] = [empty_idx for _ in specs]
        if self._empty or not specs:
            return out_faces, out_border

        active_ids, starts_l, ny_l, counts_l, ox_l, oy_l, oz_l, cell_l, total_pts = self._pack_active_grids(
            specs, touching
        )
        if total_pts == 0:
            return out_faces, out_border

        dirs_arr = np.asarray(directions, dtype=np.float64).reshape(2, 3)
        dirs_norm = dirs_arr / np.linalg.norm(dirs_arr, axis=1, keepdims=True)
        d0x, d0y, d0z = float(dirs_norm[0, 0]), float(dirs_norm[0, 1]), float(dirs_norm[0, 2])
        d1x, d1y, d1z = float(dirs_norm[1, 0]), float(dirs_norm[1, 1]), float(dirs_norm[1, 2])

        b = self._bvh
        ox, oy, oz = float(b.origin[0]), float(b.origin[1]), float(b.origin[2])
        kernel = _get_module("raytrace", RAYTRACE_CUDA, _RAYTRACE_KERNELS)["inside_solid_grids_kernel"]
        d_starts = DeviceBuffer.from_array(np.array(starts_l, dtype=np.int32))
        d_ny = DeviceBuffer.from_array(np.array(ny_l, dtype=np.int32))
        d_ox = DeviceBuffer.from_array(np.array(ox_l, dtype=np.float64))
        d_oy = DeviceBuffer.from_array(np.array(oy_l, dtype=np.float64))
        d_oz = DeviceBuffer.from_array(np.array(oz_l, dtype=np.float64))
        d_cell = DeviceBuffer.from_array(np.array(cell_l, dtype=np.float64))
        d_face, d_bord = DeviceBuffer(total_pts * 4), DeviceBuffer(total_pts)
        try:
            kernel.launch(
                _grid_1d(total_pts, _TRACE_BLOCK_SIZE),
                _TRACE_BLOCK_SIZE,
                b.d_bmin,
                b.d_bmax,
                b.d_left,
                b.d_right,
                b.d_leaf_v0,
                b.d_leaf_e1,
                b.d_leaf_e2,
                b.d_leaf_face_ids,
                b.d_sorted_tri,
                b.d_verts_f64,
                b.d_faces,
                np.int32(b.n_internal),
                np.float64(ox),
                np.float64(oy),
                np.float64(oz),
                d_starts,
                d_ny,
                d_ox,
                d_oy,
                d_oz,
                d_cell,
                np.int32(len(active_ids)),
                np.int32(total_pts),
                np.float64(d0x),
                np.float64(d0y),
                np.float64(d0z),
                np.float64(d1x),
                np.float64(d1y),
                np.float64(d1z),
                np.float64(touching),
                np.int32(most_touching),
                d_face,
                d_bord,
            )
            cuda_synchronize()
            faces_all = d_face.to_array(np.int32, (total_pts,)).astype(np.int64)
            bord_all = d_bord.to_array(np.uint8, (total_pts,)) != 0
        finally:
            for buf in (d_starts, d_ny, d_ox, d_oy, d_oz, d_cell, d_face, d_bord):
                buf.free()

        cuts = np.cumsum(counts_l)[:-1]
        for idx, f_part, b_part in zip(active_ids, np.split(faces_all, cuts), np.split(bord_all, cuts), strict=True):
            out_faces[idx] = f_part
            if b_part.any():
                out_border[idx] = np.flatnonzero(b_part)
        return out_faces, out_border


__all__ = [
    "CUDA_PAIR_CHUNK",
    "CUDA_RAY_CHUNK",
    "CUDA_SOLID_CHUNK",
    "RAY_EPSILON",
    "CudaBVH",
    "CudaRayIntersector",
    "cuda_raytrace_available",
]
