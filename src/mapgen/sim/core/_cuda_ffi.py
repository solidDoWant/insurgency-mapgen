"""Generic ``jax.ffi`` + NVRTC CUDA kernel dispatcher with zero ``nvcc`` dependency.

Compiles a tiny (~150 LOC) C++ trampoline shared library once via ``g++`` against
``jax.ffi.include_dir()`` headers and caches the resulting ``.so`` on disk under
``$MAPGEN_CUDA_FFI_CACHE_DIR`` (or ``default_cache_dir() / "ffi"``). At runtime, the
trampoline dynamically loads ``libcuda.so.1`` via ``dlopen``/``dlsym``, extracts XLA's
active ``CUstream`` and device buffer pointers from ``XLA_FFI_CallFrame``, and invokes
``cuLaunchKernel`` on ``CUfunction`` handles compiled by :mod:`mapgen.sim._cuda_nvrtc`.

Because the handler advertises ``XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE``,
XLA:GPU can capture NVRTC kernel launches directly into CUDA Graphs / command buffers.

On CPU-only hosts or when ``MAPGEN_CUDA_FFI=0`` is set, :func:`cuda_ffi_available`
returns ``False`` cleanly with zero errors.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import jax
import numpy as np

from mapgen.analyze.cache import default_cache_dir
from mapgen.sim._cuda_nvrtc import CudaFunction, compile_module, cuda_available

logger = logging.getLogger(__name__)

CUDA_FFI_TARGET: Final[str] = "mapgen_cuda_nvrtc_launch"
_CUDA_FFI_ENV: Final[str] = "MAPGEN_CUDA_FFI"
_CUDA_FFI_CACHE_ENV: Final[str] = "MAPGEN_CUDA_FFI_CACHE_DIR"
_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "off", "no"})

_FFI_CPP_SOURCE: Final[str] = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string_view>

#include "xla/ffi/api/c_api.h"

namespace {

using CUresult = int;
using CUfunction = void*;
using CUstream = void*;
using CuLaunchKernelFn = CUresult (*)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);
using CuGetErrorNameFn = CUresult (*)(CUresult, const char**);

struct CudaDriverApi {
  void* lib = nullptr;
  CuLaunchKernelFn launch = nullptr;
  CuGetErrorNameFn get_error_name = nullptr;

  CudaDriverApi() {
    lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib != nullptr) {
      launch = reinterpret_cast<CuLaunchKernelFn>(dlsym(lib, "cuLaunchKernel"));
      get_error_name = reinterpret_cast<CuGetErrorNameFn>(dlsym(lib, "cuGetErrorName"));
    }
  }
};

const CudaDriverApi& GetCudaDriver() {
  static const CudaDriverApi api;
  return api;
}

XLA_FFI_Error* MakeError(const XLA_FFI_Api* api, XLA_FFI_Error_Code code, const char* msg) {
  XLA_FFI_Error_Create_Args args{
      XLA_FFI_Error_Create_Args_STRUCT_SIZE,
      nullptr,
      msg,
      code,
  };
  return api->XLA_FFI_Error_Create(&args);
}

bool ReadInt64Scalar(const XLA_FFI_Scalar* s, int64_t* out) {
  if (s == nullptr || s->value == nullptr) return false;
  switch (s->dtype) {
    case XLA_FFI_DataType_S32:
      *out = static_cast<int64_t>(*static_cast<const int32_t*>(s->value));
      return true;
    case XLA_FFI_DataType_U32:
      *out = static_cast<int64_t>(*static_cast<const uint32_t*>(s->value));
      return true;
    case XLA_FFI_DataType_S64:
      *out = *static_cast<const int64_t*>(s->value);
      return true;
    case XLA_FFI_DataType_U64:
      *out = static_cast<int64_t>(*static_cast<const uint64_t*>(s->value));
      return true;
    default:
      return false;
  }
}

constexpr int kMaxBuffers = 128;
constexpr int kMaxParams = 192;

}  // namespace

extern "C" XLA_FFI_Error* mapgen_cuda_ffi_launch(XLA_FFI_CallFrame* cf) {
  if (cf == nullptr) return nullptr;

  if (cf->extension_start != nullptr &&
      cf->extension_start->type == XLA_FFI_Extension_Metadata) {
    auto* ext = reinterpret_cast<XLA_FFI_Metadata_Extension*>(cf->extension_start);
    ext->metadata->api_version = XLA_FFI_Api_Version{
        XLA_FFI_Api_Version_STRUCT_SIZE,
        nullptr,
        XLA_FFI_API_MAJOR,
        XLA_FFI_API_MINOR,
    };
    ext->metadata->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
    return nullptr;
  }

  if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) {
    return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                     "mapgen_cuda_ffi_launch only supports EXECUTE stage");
  }

  int64_t fn_ptr = 0;
  int64_t grid_x = 1, grid_y = 1, grid_z = 1;
  int64_t block_x = 1, block_y = 1, block_z = 1;
  int64_t shared_mem = 0;
  const int32_t* i32_data = nullptr;
  size_t i32_len = 0;
  const float* f32_data = nullptr;
  size_t f32_len = 0;
  const int64_t* i64_data = nullptr;
  size_t i64_len = 0;

  for (int64_t i = 0; i < cf->attrs.size; ++i) {
    const XLA_FFI_ByteSpan* name_span = cf->attrs.names[i];
    std::string_view name(name_span->ptr, name_span->len);
    const XLA_FFI_AttrType atype = cf->attrs.types[i];
    if (atype == XLA_FFI_AttrType_SCALAR) {
      const auto* sc = static_cast<const XLA_FFI_Scalar*>(cf->attrs.attrs[i]);
      if (name == "fn_ptr") {
        ReadInt64Scalar(sc, &fn_ptr);
      } else if (name == "grid_x") {
        ReadInt64Scalar(sc, &grid_x);
      } else if (name == "grid_y") {
        ReadInt64Scalar(sc, &grid_y);
      } else if (name == "grid_z") {
        ReadInt64Scalar(sc, &grid_z);
      } else if (name == "block_x") {
        ReadInt64Scalar(sc, &block_x);
      } else if (name == "block_y") {
        ReadInt64Scalar(sc, &block_y);
      } else if (name == "block_z") {
        ReadInt64Scalar(sc, &block_z);
      } else if (name == "shared_mem") {
        ReadInt64Scalar(sc, &shared_mem);
      }
    } else if (atype == XLA_FFI_AttrType_ARRAY) {
      const auto* arr = static_cast<const XLA_FFI_Array*>(cf->attrs.attrs[i]);
      if (name == "i32_args" && arr->dtype == XLA_FFI_DataType_S32) {
        i32_data = static_cast<const int32_t*>(arr->data);
        i32_len = arr->size;
      } else if (name == "f32_args" && arr->dtype == XLA_FFI_DataType_F32) {
        f32_data = static_cast<const float*>(arr->data);
        f32_len = arr->size;
      } else if (name == "i64_args" && arr->dtype == XLA_FFI_DataType_S64) {
        i64_data = static_cast<const int64_t*>(arr->data);
        i64_len = arr->size;
      }
    }
  }

  if (grid_x <= 0 || grid_y <= 0 || grid_z <= 0) {
    return nullptr;
  }
  if (fn_ptr == 0 || block_x <= 0 || block_y <= 0 || block_z <= 0) {
    return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                     "mapgen_cuda_ffi_launch: invalid fn_ptr or block dimensions");
  }

  const int64_t num_bufs = cf->args.size + cf->rets.size;
  const int64_t num_params = num_bufs + static_cast<int64_t>(i32_len + f32_len + i64_len);
  if (num_bufs > kMaxBuffers || num_params > kMaxParams) {
    return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                     "mapgen_cuda_ffi_launch: too many buffers or kernel parameters");
  }

  const CudaDriverApi& cuda = GetCudaDriver();
  if (cuda.launch == nullptr) {
    return MakeError(cf->api, XLA_FFI_Error_Code_UNAVAILABLE,
                     "mapgen_cuda_ffi_launch: libcuda.so.1 / cuLaunchKernel unavailable");
  }

  XLA_FFI_Stream_Get_Args stream_args{
      XLA_FFI_Stream_Get_Args_STRUCT_SIZE,
      nullptr,
      cf->ctx,
      nullptr,
  };
  if (XLA_FFI_Error* err = cf->api->XLA_FFI_Stream_Get(&stream_args)) {
    return err;
  }

  void* buf_ptrs[kMaxBuffers];
  void* kernel_params[kMaxParams];
  int b = 0;
  int p = 0;
  for (int64_t i = 0; i < cf->args.size; ++i) {
    buf_ptrs[b] = static_cast<const XLA_FFI_Buffer*>(cf->args.args[i])->data;
    kernel_params[p++] = &buf_ptrs[b++];
  }
  for (int64_t i = 0; i < cf->rets.size; ++i) {
    buf_ptrs[b] = static_cast<const XLA_FFI_Buffer*>(cf->rets.rets[i])->data;
    kernel_params[p++] = &buf_ptrs[b++];
  }
  for (size_t i = 0; i < i32_len; ++i) {
    kernel_params[p++] = const_cast<void*>(static_cast<const void*>(&i32_data[i]));
  }
  for (size_t i = 0; i < f32_len; ++i) {
    kernel_params[p++] = const_cast<void*>(static_cast<const void*>(&f32_data[i]));
  }
  for (size_t i = 0; i < i64_len; ++i) {
    kernel_params[p++] = const_cast<void*>(static_cast<const void*>(&i64_data[i]));
  }

  CUresult status = cuda.launch(
      reinterpret_cast<CUfunction>(static_cast<uintptr_t>(fn_ptr)),
      static_cast<unsigned int>(grid_x),
      static_cast<unsigned int>(grid_y),
      static_cast<unsigned int>(grid_z),
      static_cast<unsigned int>(block_x),
      static_cast<unsigned int>(block_y),
      static_cast<unsigned int>(block_z),
      static_cast<unsigned int>(shared_mem),
      static_cast<CUstream>(stream_args.stream),
      kernel_params,
      nullptr);
  if (status != 0) {
    const char* err_name = nullptr;
    if (cuda.get_error_name != nullptr) {
      cuda.get_error_name(status, &err_name);
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "cuLaunchKernel failed: %s (code=%d)",
                  err_name != nullptr ? err_name : "UNKNOWN", status);
    return MakeError(cf->api, XLA_FFI_Error_Code_INTERNAL, msg);
  }
  return nullptr;
}
"""


class _FfiRuntimeState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lib_handle: ctypes.CDLL | None = None
        self.lib_path: Path | None = None
        self.registered: bool = False
        self.cxx_version_cache: dict[tuple[str, ...], str] = {}


_STATE: Final = _FfiRuntimeState()


def ffi_cache_dir() -> Path | None:
    """Return persistent disk cache directory for the compiled FFI shared library."""
    env_dir = os.environ.get(_CUDA_FFI_CACHE_ENV, "").strip()
    target = Path(env_dir) if env_dir else (default_cache_dir() / "ffi")
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if not os.access(target, os.R_OK | os.W_OK):
        return None
    return target


def detect_cxx_compiler() -> tuple[str, ...] | None:
    """Detect an available C++ compiler command prefix in preference order.

    Order: ``g++``, ``clang++``, ``zig c++``, ``python -m ziglang c++``.
    """
    for exe in ("g++", "clang++"):
        found = shutil.which(exe)
        if found is not None:
            return (found,)
    zig = shutil.which("zig")
    if zig is not None:
        return (zig, "c++")
    if importlib.util.find_spec("ziglang") is not None:
        return (sys.executable, "-m", "ziglang", "c++")
    return None


def _cxx_version(compiler: tuple[str, ...] | None) -> str:
    if compiler is None:
        return ""
    cached = _STATE.cxx_version_cache.get(compiler)
    if cached is not None:
        return cached
    try:
        out = subprocess.check_output([*compiler, "--version"], text=True, stderr=subprocess.STDOUT, timeout=15)
        version = out.splitlines()[0].strip() if out else " ".join(compiler)
    except (OSError, subprocess.SubprocessError):
        version = ""
    _STATE.cxx_version_cache[compiler] = version
    return version


def _ffi_source_digest(compiler: tuple[str, ...] | None = None) -> str:
    resolved = detect_cxx_compiler() if compiler is None else compiler
    include_dir = Path(jax.ffi.include_dir())
    c_api_path = include_dir / "xla" / "ffi" / "api" / "c_api.h"
    header_bytes = b""
    with contextlib.suppress(OSError):
        header_bytes = c_api_path.read_bytes()
    h = hashlib.sha256()
    h.update(b"mapgen_cuda_ffi_v1\n")
    h.update(_cxx_version(resolved).encode("utf-8"))
    h.update(b"\n")
    h.update(header_bytes)
    h.update(b"\n")
    h.update(_FFI_CPP_SOURCE.encode("utf-8"))
    return h.hexdigest()[:24]


def _cached_so_path(compiler: tuple[str, ...] | None = None) -> Path | None:
    cache = ffi_cache_dir()
    if cache is None:
        return None
    return cache / f"mapgen_cuda_ffi_{_ffi_source_digest(compiler)}.so"


def build_ffi_library() -> Path:
    """Compile (or reuse disk-cached) C++ XLA FFI trampoline shared library."""
    with _STATE.lock:
        if _STATE.lib_path is not None and _STATE.lib_path.is_file():
            return _STATE.lib_path
        compiler = detect_cxx_compiler()
        so_path = _cached_so_path(compiler)
        if so_path is None:
            raise RuntimeError("No writable cache directory available for mapgen CUDA FFI library")
        if so_path.is_file():
            _STATE.lib_path = so_path
            return so_path

        if compiler is None:
            raise RuntimeError(
                "A C++ compiler (g++, clang++, zig c++, or ziglang) is required to compile the CUDA FFI trampoline"
            )
        include_dir = Path(jax.ffi.include_dir())
        if not (include_dir / "xla" / "ffi" / "api" / "c_api.h").is_file():
            raise RuntimeError(f"XLA FFI headers not found under {include_dir}")

        suffix = f".{os.getpid()}.{threading.get_ident()}"
        src_path = so_path.with_name(f"{so_path.stem}{suffix}.cc")
        tmp_so = so_path.with_name(f"{so_path.stem}{suffix}.so")
        try:
            src_path.write_text(_FFI_CPP_SOURCE, encoding="utf-8")
            cmd = [
                *compiler,
                "-shared",
                "-fPIC",
                "-O2",
                "-std=c++17",
                f"-I{include_dir}",
                "-o",
                str(tmp_so),
                str(src_path),
                "-ldl",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
            if res.returncode != 0:
                raise RuntimeError(f"Failed to compile CUDA FFI trampoline (rc={res.returncode}):\n{res.stderr}")
            tmp_so.replace(so_path)
        finally:
            with contextlib.suppress(OSError):
                src_path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                tmp_so.unlink(missing_ok=True)

        _STATE.lib_path = so_path
        return so_path


def load_ffi_library() -> ctypes.CDLL:
    """Build (if needed) and ``dlopen`` the C++ XLA FFI trampoline shared library."""
    so_path = build_ffi_library()
    with _STATE.lock:
        if _STATE.lib_handle is None:
            _STATE.lib_handle = ctypes.CDLL(str(so_path))
        return _STATE.lib_handle


def ensure_ffi_registered() -> str:
    """Register :data:`CUDA_FFI_TARGET` on the XLA ``CUDA`` platform (idempotent)."""
    if _STATE.registered:
        return CUDA_FFI_TARGET
    lib = load_ffi_library()
    with _STATE.lock:
        if _STATE.registered:
            return CUDA_FFI_TARGET
        sym = lib.mapgen_cuda_ffi_launch
        addr = ctypes.cast(sym, ctypes.c_void_p).value
        if not addr:
            raise RuntimeError("Failed to resolve mapgen_cuda_ffi_launch symbol address")
        capsule = jax.ffi.pycapsule(addr)
        jax.ffi.register_ffi_target(CUDA_FFI_TARGET, capsule, platform="CUDA", api_version=1)
        _STATE.registered = True
        return CUDA_FFI_TARGET


def cuda_ffi_available() -> bool:
    """Return ``True`` when the JAX GPU backend, NVRTC, ``libcuda.so.1``, and FFI trampoline are usable."""
    if os.environ.get(_CUDA_FFI_ENV, "").strip().lower() in _FALSY:
        return False
    try:
        is_gpu = jax.default_backend() == "gpu"
    except Exception:
        is_gpu = False
    if not (is_gpu and cuda_available()):
        return False
    compiler = detect_cxx_compiler()
    so_path = _cached_so_path(compiler)
    if so_path is not None and so_path.is_file():
        return True
    include_dir = Path(jax.ffi.include_dir())
    return compiler is not None and (include_dir / "xla" / "ffi" / "api" / "c_api.h").is_file()


def _cuda_fn_ptr(fn: CudaFunction) -> int:
    ptr = fn._handle.value
    if not ptr:
        raise RuntimeError(f"CUDA kernel {fn.name!r} has a null CUfunction handle")
    return int(ptr)


def make_cuda_ffi_call(
    source: str,
    kernel_name: str,
    result_shape_dtypes: Any,
    *,
    grid: int | tuple[int, int, int],
    block: int | tuple[int, int, int],
    shared_mem: int = 0,
    i32_args: Sequence[int] = (),
    f32_args: Sequence[float] = (),
    i64_args: Sequence[int] = (),
    nvrtc_options: Sequence[str] = (),
    vmap_method: str | None = "sequential",
) -> Callable[..., Any]:
    """Compile NVRTC ``kernel_name`` and return a JAX ``ffi_call`` launcher for it.

    Kernel parameter order in CUDA C++ must be:
    ``(in_bufs..., out_bufs..., i32_args..., f32_args..., i64_args...)``.
    """
    target = ensure_ffi_registered()
    mod = compile_module(source, (kernel_name,), options=nvrtc_options)
    fn_ptr = _cuda_fn_ptr(mod[kernel_name])
    gx, gy, gz = (int(grid), 1, 1) if isinstance(grid, int) else (int(grid[0]), int(grid[1]), int(grid[2]))
    bx, by, bz = (int(block), 1, 1) if isinstance(block, int) else (int(block[0]), int(block[1]), int(block[2]))

    attrs: dict[str, Any] = {
        "fn_ptr": np.int64(fn_ptr),
        "grid_x": np.int32(gx),
        "grid_y": np.int32(gy),
        "grid_z": np.int32(gz),
        "block_x": np.int32(bx),
        "block_y": np.int32(by),
        "block_z": np.int32(bz),
        "shared_mem": np.int32(shared_mem),
    }
    if i32_args:
        attrs["i32_args"] = np.asarray(i32_args, dtype=np.int32)
    if f32_args:
        attrs["f32_args"] = np.asarray(f32_args, dtype=np.float32)
    if i64_args:
        attrs["i64_args"] = np.asarray(i64_args, dtype=np.int64)

    call = jax.ffi.ffi_call(target, result_shape_dtypes, vmap_method=vmap_method)

    def _invoke(*inputs: jax.Array) -> Any:
        return call(*inputs, **attrs)

    return _invoke


__all__ = [
    "CUDA_FFI_TARGET",
    "build_ffi_library",
    "cuda_ffi_available",
    "detect_cxx_compiler",
    "ensure_ffi_registered",
    "ffi_cache_dir",
    "load_ffi_library",
    "make_cuda_ffi_call",
]
