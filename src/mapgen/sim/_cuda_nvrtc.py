"""Zero-dependency NVRTC + CUDA Driver API runtime helper via ``ctypes``.

Compiles CUDA C++ kernels at runtime using NVRTC (``libnvrtc.so*``, CUDA-version-agnostic across
CUDA 12, CUDA 13, and system installations) and launches them through ``libcuda.so.1``, sharing the
device's primary CUDA context cleanly alongside JAX (regardless of initialization order).

Compiled PTX is cached on disk under ``default_cache_dir() / "nvrtc"`` keyed by the SHA-256 digest
of the source, target compute architecture, compile options, and NVRTC version. On CPU-only hosts or
when ``MAPGEN_SIM_DEVICE=cpu`` / ``MAPGEN_CUDA_NVRTC=0`` is set, :func:`cuda_available` returns
``False`` cleanly with zero errors.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import logging
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.analyze.cache import default_cache_dir
from mapgen.sim._gpu_lock import JAX_DEVICE_LOCK

logger = logging.getLogger(__name__)

_SIM_DEVICE_ENV: Final = "MAPGEN_SIM_DEVICE"
_CUDA_NVRTC_ENV: Final = "MAPGEN_CUDA_NVRTC"
_FALSY: Final = frozenset({"0", "false", "off", "no"})

_CU_DEVICE_ATTR_CC_MAJOR: Final = 75
_CU_DEVICE_ATTR_CC_MINOR: Final = 76


class CudaError(RuntimeError):
    """Raised when a CUDA Driver API or NVRTC call fails."""


class _CudaRuntime:
    """Singleton handle to ``libcuda.so.1``, ``libnvrtc.so.12``, and device 0's primary context."""

    def __init__(self) -> None:
        self._lock = JAX_DEVICE_LOCK
        self._init_done = False
        self._available = False
        self._cuda: ctypes.CDLL | None = None
        self._nvrtc: ctypes.CDLL | None = None
        self._device = ctypes.c_int(0)
        self._primary_ctx = ctypes.c_void_p(0)
        self._cc_major = 0
        self._cc_minor = 0
        self._nvrtc_version = (0, 0)
        self._modules: dict[str, CudaModule] = {}

    def _load_nvrtc(self) -> ctypes.CDLL | None:
        candidates: list[str] = []
        seen: set[str] = set()

        def _add(path: str) -> None:
            if path not in seen:
                seen.add(path)
                candidates.append(path)

        # Discover bundled NVRTC shared libraries from any installed nvidia package (CUDA 12, 13, etc.).
        for mod_name in ("nvidia.cuda_nvrtc", "nvidia.cu13", "nvidia.cu12", "nvidia"):
            try:
                mod = __import__(mod_name, fromlist=["__path__"])
            except ImportError:
                continue
            for root in getattr(mod, "__path__", ()):
                root_path = Path(root)
                for lib_dir in (root_path / "lib", root_path / "lib64", root_path / "cuda_nvrtc" / "lib"):
                    if not lib_dir.is_dir():
                        continue
                    matches = sorted(
                        (
                            p
                            for p in lib_dir.iterdir()
                            if p.is_file()
                            and p.name.startswith("libnvrtc.so")
                            and "builtins" not in p.name
                            and ".alt." not in p.name
                        ),
                        reverse=True,
                    )
                    for p in matches:
                        _add(str(p))

        for name in ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"):
            _add(name)
        for path in candidates:
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
        return None

    def _setup_signatures(self, cuda: ctypes.CDLL, nvrtc: ctypes.CDLL) -> None:
        c_int, c_uint, c_size_t = ctypes.c_int, ctypes.c_uint, ctypes.c_size_t
        c_void_p, c_char_p, c_uint64 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64
        p_int, p_size_t = ctypes.POINTER(c_int), ctypes.POINTER(c_size_t)
        p_void_p, p_uint64, p_char_p = ctypes.POINTER(c_void_p), ctypes.POINTER(c_uint64), ctypes.POINTER(c_char_p)

        cuda_sigs: dict[str, tuple[list[Any], Any]] = {
            "cuInit": ([c_uint], c_int),
            "cuDeviceGetCount": ([p_int], c_int),
            "cuDeviceGet": ([p_int, c_int], c_int),
            "cuDeviceGetAttribute": ([p_int, c_int, c_int], c_int),
            "cuDevicePrimaryCtxRetain": ([p_void_p, c_int], c_int),
            "cuCtxGetCurrent": ([p_void_p], c_int),
            "cuCtxSetCurrent": ([c_void_p], c_int),
            "cuCtxSynchronize": ([], c_int),
            "cuModuleLoadData": ([p_void_p, c_void_p], c_int),
            "cuModuleGetFunction": ([p_void_p, c_void_p, c_char_p], c_int),
            "cuMemAlloc_v2": ([p_uint64, c_size_t], c_int),
            "cuMemFree_v2": ([c_uint64], c_int),
            "cuMemcpyHtoD_v2": ([c_uint64, c_void_p, c_size_t], c_int),
            "cuMemcpyDtoH_v2": ([c_void_p, c_uint64, c_size_t], c_int),
            "cuMemsetD8_v2": ([c_uint64, ctypes.c_ubyte, c_size_t], c_int),
            "cuMemGetInfo_v2": ([p_size_t, p_size_t], c_int),
            "cuLaunchKernel": (
                [c_void_p, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_void_p, p_void_p, p_void_p],
                c_int,
            ),
            "cuGetErrorName": ([c_int, p_char_p], c_int),
        }
        for name, (argtypes, restype) in cuda_sigs.items():
            fn = getattr(cuda, name)
            fn.argtypes, fn.restype = argtypes, restype

        nvrtc_sigs: dict[str, tuple[list[Any], Any]] = {
            "nvrtcVersion": ([p_int, p_int], c_int),
            "nvrtcCreateProgram": ([p_void_p, c_char_p, c_char_p, c_int, p_char_p, p_char_p], c_int),
            "nvrtcCompileProgram": ([c_void_p, c_int, p_char_p], c_int),
            "nvrtcGetProgramLogSize": ([c_void_p, p_size_t], c_int),
            "nvrtcGetProgramLog": ([c_void_p, c_char_p], c_int),
            "nvrtcGetPTXSize": ([c_void_p, p_size_t], c_int),
            "nvrtcGetPTX": ([c_void_p, c_char_p], c_int),
            "nvrtcDestroyProgram": ([p_void_p], c_int),
        }
        for name, (argtypes, restype) in nvrtc_sigs.items():
            fn = getattr(nvrtc, name)
            fn.argtypes, fn.restype = argtypes, restype

    def _probe_device(self, cuda: ctypes.CDLL, nvrtc: ctypes.CDLL) -> bool:
        count = ctypes.c_int(0)
        dev = ctypes.c_int(0)
        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        n_maj, n_min = ctypes.c_int(0), ctypes.c_int(0)
        ctx = ctypes.c_void_p(0)
        ok = (
            cuda.cuInit(0) == 0
            and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0
            and cuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
            and cuda.cuDeviceGetAttribute(ctypes.byref(major), _CU_DEVICE_ATTR_CC_MAJOR, dev) == 0
            and cuda.cuDeviceGetAttribute(ctypes.byref(minor), _CU_DEVICE_ATTR_CC_MINOR, dev) == 0
            and nvrtc.nvrtcVersion(ctypes.byref(n_maj), ctypes.byref(n_min)) == 0
            and cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
        )
        if not ok:
            return False
        self._cuda = cuda
        self._nvrtc = nvrtc
        self._device = dev
        self._primary_ctx = ctx
        self._cc_major = int(major.value)
        self._cc_minor = int(minor.value)
        self._nvrtc_version = (int(n_maj.value), int(n_min.value))
        return True

    def _init(self) -> bool:
        with self._lock:
            if self._init_done:
                return self._available
            self._init_done = True
            try:
                cuda = ctypes.CDLL("libcuda.so.1")
            except OSError:
                return False
            nvrtc = self._load_nvrtc()
            if nvrtc is None:
                return False
            try:
                self._setup_signatures(cuda, nvrtc)
            except AttributeError:
                return False
            self._available = self._probe_device(cuda, nvrtc)
            return self._available

    def available(self) -> bool:
        if os.environ.get(_SIM_DEVICE_ENV, "").strip().lower() == "cpu":
            return False
        if os.environ.get(_CUDA_NVRTC_ENV, "").strip().lower() in _FALSY:
            return False
        return self._init()

    def check_cu(self, status: int, op: str) -> None:
        if status == 0:
            return
        name_p = ctypes.c_char_p(None)
        if self._cuda is not None and self._cuda.cuGetErrorName(status, ctypes.byref(name_p)) == 0 and name_p.value:
            err = name_p.value.decode("utf-8", errors="replace")
        else:
            err = f"code={status}"
        raise CudaError(f"CUDA driver call {op} failed: {err}")

    def ensure_context(self) -> ctypes.CDLL:
        if not self.available() or self._cuda is None:
            raise CudaError("CUDA NVRTC runtime is not available")
        cur = ctypes.c_void_p(0)
        self.check_cu(self._cuda.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
        if not cur.value:
            self.check_cu(self._cuda.cuCtxSetCurrent(self._primary_ctx), "cuCtxSetCurrent")
        return self._cuda

    @property
    def arch(self) -> str:
        if not self.available():
            raise CudaError("CUDA NVRTC runtime is not available")
        return f"compute_{self._cc_major}{self._cc_minor}"

    @property
    def nvrtc_version(self) -> tuple[int, int]:
        if not self.available():
            raise CudaError("CUDA NVRTC runtime is not available")
        return self._nvrtc_version

    def _nvrtc_build_ptx(self, source: str, all_opts: tuple[str, ...]) -> bytes:
        assert self._nvrtc is not None
        nvrtc = self._nvrtc
        prog = ctypes.c_void_p(0)
        res = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode("utf-8"), b"kernel.cu", 0, None, None)
        if res != 0:
            raise CudaError(f"nvrtcCreateProgram failed: code={res}")
        try:
            opt_bytes = [o.encode("utf-8") for o in all_opts]
            opt_arr = (ctypes.c_char_p * len(opt_bytes))(*opt_bytes)
            comp = nvrtc.nvrtcCompileProgram(prog, len(opt_bytes), opt_arr)
            if comp != 0:
                log_size = ctypes.c_size_t(0)
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
                buf = ctypes.create_string_buffer(max(int(log_size.value), 1))
                nvrtc.nvrtcGetProgramLog(prog, buf)
                raise CudaError(f"nvrtcCompileProgram failed (code={comp}):\n{buf.value.decode('utf-8', 'replace')}")
            ptx_size = ctypes.c_size_t(0)
            if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)) != 0:
                raise CudaError("nvrtcGetPTXSize failed")
            ptx_buf = ctypes.create_string_buffer(int(ptx_size.value))
            if nvrtc.nvrtcGetPTX(prog, ptx_buf) != 0:
                raise CudaError("nvrtcGetPTX failed")
            return bytes(ptx_buf.raw)
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    def _compile_ptx(self, source: str, options: tuple[str, ...]) -> bytes:
        arch = self.arch
        n_maj, n_min = self._nvrtc_version
        all_opts = (f"--gpu-architecture={arch}", *options)
        digest = hashlib.sha256(f"v1|{arch}|nvrtc={n_maj}.{n_min}|opts={all_opts!r}\n{source}".encode()).hexdigest()
        cache_dir = nvrtc_cache_dir()
        cache_path = cache_dir / f"{digest}.ptx" if cache_dir is not None else None
        if cache_path is not None:
            with contextlib.suppress(OSError):
                return cache_path.read_bytes()
        ptx = self._nvrtc_build_ptx(source, all_opts)
        if cache_path is not None:
            part = cache_path.with_name(f"{digest}.{os.getpid()}.{threading.get_ident()}.part")
            try:
                part.write_bytes(ptx)
                part.replace(cache_path)
            except OSError:
                pass
            finally:
                with contextlib.suppress(OSError):
                    part.unlink(missing_ok=True)
        return ptx

    def compile_module(
        self,
        source: str,
        kernel_names: Sequence[str],
        *,
        options: Sequence[str] = (),
    ) -> CudaModule:
        opts = tuple(options)
        key = hashlib.sha256(f"{self.arch}|{opts!r}|{tuple(kernel_names)!r}\n{source}".encode()).hexdigest()
        with self._lock:
            cuda = self.ensure_context()
            cached = self._modules.get(key)
            if cached is not None:
                return cached
            ptx = self._compile_ptx(source, opts)
            mod_handle = ctypes.c_void_p(0)
            ptx_buf = ctypes.create_string_buffer(ptx)
            self.check_cu(cuda.cuModuleLoadData(ctypes.byref(mod_handle), ptx_buf), "cuModuleLoadData")
            funcs: dict[str, CudaFunction] = {}
            for name in kernel_names:
                fn_handle = ctypes.c_void_p(0)
                self.check_cu(
                    cuda.cuModuleGetFunction(ctypes.byref(fn_handle), mod_handle, name.encode("utf-8")),
                    f"cuModuleGetFunction({name})",
                )
                funcs[name] = CudaFunction(self, fn_handle, name)
            module = CudaModule(mod_handle, funcs)
            self._modules[key] = module
            return module

    def synchronize(self) -> None:
        with self._lock:
            cuda = self.ensure_context()
            self.check_cu(cuda.cuCtxSynchronize(), "cuCtxSynchronize")

    def mem_info(self) -> tuple[int, int]:
        with self._lock:
            cuda = self.ensure_context()
            free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
            self.check_cu(cuda.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)), "cuMemGetInfo_v2")
            return int(free_b.value), int(total_b.value)


_RUNTIME: Final = _CudaRuntime()


def nvrtc_cache_dir() -> Path | None:
    """Persistent disk cache directory for compiled NVRTC PTX, or ``None`` if unavailable."""
    target = default_cache_dir() / "nvrtc"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if not os.access(target, os.R_OK | os.W_OK):
        return None
    return target


def cuda_available() -> bool:
    """Return ``True`` when NVRTC + CUDA Driver API are usable on device 0."""
    return _RUNTIME.available()


def cuda_synchronize() -> None:
    """Synchronize the current CUDA context."""
    _RUNTIME.synchronize()


def cuda_mem_info() -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` of device memory on device 0."""
    return _RUNTIME.mem_info()


def compile_module(
    source: str,
    kernel_names: Sequence[str],
    *,
    options: Sequence[str] = (),
) -> CudaModule:
    """Compile (or load from cache) CUDA C++ ``source`` and extract ``kernel_names``."""
    return _RUNTIME.compile_module(source, kernel_names, options=options)


class DeviceBuffer:
    """Owned GPU memory allocation managed via the CUDA Driver API."""

    def __init__(self, nbytes: int) -> None:
        self.nbytes = int(nbytes)
        self.ptr = 0
        if self.nbytes > 0:
            with JAX_DEVICE_LOCK:
                cuda = _RUNTIME.ensure_context()
                dev_ptr = ctypes.c_uint64(0)
                _RUNTIME.check_cu(cuda.cuMemAlloc_v2(ctypes.byref(dev_ptr), self.nbytes), "cuMemAlloc_v2")
                self.ptr = int(dev_ptr.value)

    @classmethod
    def from_array(cls, arr: npt.NDArray[Any]) -> DeviceBuffer:
        """Allocate device memory and copy ``arr`` (converted to C-contiguous if needed) to the GPU."""
        contig = np.ascontiguousarray(arr)
        buf = cls(contig.nbytes)
        if contig.nbytes > 0:
            buf.copy_from_host(contig)
        return buf

    @classmethod
    def zeros(cls, nbytes: int) -> DeviceBuffer:
        """Allocate zero-initialized device memory."""
        buf = cls(nbytes)
        buf.zero()
        return buf

    def zero(self) -> None:
        """Fill the buffer with zero bytes on the GPU."""
        if self.nbytes > 0 and self.ptr:
            with JAX_DEVICE_LOCK:
                cuda = _RUNTIME.ensure_context()
                _RUNTIME.check_cu(cuda.cuMemsetD8_v2(self.ptr, 0, self.nbytes), "cuMemsetD8_v2")

    def copy_from_host(self, arr: npt.NDArray[Any]) -> None:
        """Copy a C-contiguous NumPy array into this buffer."""
        contig = np.ascontiguousarray(arr)
        if contig.nbytes > self.nbytes:
            raise ValueError(f"Host array ({contig.nbytes} B) exceeds DeviceBuffer ({self.nbytes} B)")
        if contig.nbytes > 0:
            with JAX_DEVICE_LOCK:
                cuda = _RUNTIME.ensure_context()
                _RUNTIME.check_cu(
                    cuda.cuMemcpyHtoD_v2(self.ptr, ctypes.c_void_p(int(contig.ctypes.data)), contig.nbytes),
                    "cuMemcpyHtoD_v2",
                )

    def to_array(self, dtype: npt.DTypeLike, shape: int | tuple[int, ...]) -> npt.NDArray[Any]:
        """Copy device memory back into a freshly allocated NumPy array of ``(shape, dtype)``."""
        out: npt.NDArray[Any] = np.empty(shape, dtype=dtype)
        if out.nbytes > self.nbytes:
            raise ValueError(f"Requested {out.nbytes} B exceeds DeviceBuffer ({self.nbytes} B)")
        if out.nbytes > 0:
            with JAX_DEVICE_LOCK:
                cuda = _RUNTIME.ensure_context()
                _RUNTIME.check_cu(
                    cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(int(out.ctypes.data)), self.ptr, out.nbytes),
                    "cuMemcpyDtoH_v2",
                )
        return out

    def free(self) -> None:
        """Release the underlying GPU allocation (idempotent)."""
        ptr = self.ptr
        if ptr:
            self.ptr = 0
            try:
                with JAX_DEVICE_LOCK:
                    cuda = _RUNTIME.ensure_context()
                    cuda.cuMemFree_v2(ptr)
            except Exception:
                pass

    def __enter__(self) -> DeviceBuffer:
        return self

    def __exit__(self, *_: object) -> None:
        self.free()

    def __del__(self) -> None:
        self.free()


_NP_SCALAR_CTYPES: Final[dict[type[Any], Any]] = {
    np.int32: ctypes.c_int32,
    np.uint32: ctypes.c_uint32,
    np.int64: ctypes.c_int64,
    np.uint64: ctypes.c_uint64,
    np.float32: ctypes.c_float,
    np.float64: ctypes.c_double,
}


def _pack_arg(arg: Any) -> Any:
    if isinstance(arg, DeviceBuffer):
        return ctypes.c_uint64(arg.ptr)
    if isinstance(arg, ctypes._SimpleCData):
        return arg
    ctype = _NP_SCALAR_CTYPES.get(type(arg))
    if ctype is not None:
        return ctype(arg.item())
    raise TypeError(
        f"Unsupported kernel argument type {type(arg).__name__!r}; "
        "pass DeviceBuffer, ctypes scalar, or explicit numpy scalar"
    )


class CudaFunction:
    """Compiled CUDA kernel entry point."""

    def __init__(self, runtime: _CudaRuntime, handle: ctypes.c_void_p, name: str) -> None:
        self._runtime = runtime
        self._handle = handle
        self.name = name

    def launch(
        self,
        grid: int | tuple[int, int, int],
        block: int | tuple[int, int, int],
        *args: Any,
        shared_mem: int = 0,
        stream: int = 0,
    ) -> None:
        """Launch the kernel asynchronously on the current CUDA context."""
        gx, gy, gz = (grid, 1, 1) if isinstance(grid, int) else grid
        bx, by, bz = (block, 1, 1) if isinstance(block, int) else block
        if gx <= 0 or gy <= 0 or gz <= 0:
            return
        with JAX_DEVICE_LOCK:
            cuda = self._runtime.ensure_context()
            packed = [_pack_arg(a) for a in args]
            ptrs = (ctypes.c_void_p * len(packed))(*(ctypes.addressof(p) for p in packed))
            self._runtime.check_cu(
                cuda.cuLaunchKernel(
                    self._handle,
                    gx,
                    gy,
                    gz,
                    bx,
                    by,
                    bz,
                    shared_mem,
                    ctypes.c_void_p(stream),
                    ptrs,
                    None,
                ),
                f"cuLaunchKernel({self.name})",
            )


class CudaModule:
    """Loaded CUDA module exposing compiled :class:`CudaFunction` kernels."""

    def __init__(self, handle: ctypes.c_void_p, functions: dict[str, CudaFunction]) -> None:
        self._handle = handle
        self._functions = functions

    def __getitem__(self, name: str) -> CudaFunction:
        return self._functions[name]
