"""Generic ``jax.ffi`` + NVRTC CUDA kernel dispatcher with zero ``nvcc`` dependency.

Compiles a tiny (~200 LOC) C++ trampoline shared library once via ``g++`` against
``jax.ffi.include_dir()`` headers and caches the resulting ``.so`` on disk under
``$MAPGEN_CUDA_FFI_CACHE_DIR`` (or ``default_cache_dir() / "ffi"``). At runtime, the
trampoline dynamically loads ``libcuda.so.1`` via ``dlopen``/``dlsym``, extracts XLA's
active ``CUstream`` and device buffer pointers from ``XLA_FFI_CallFrame``, looks up the
process-local ``CUfunction`` handle in an internal lock-free registry keyed by a
deterministic, process-independent ``int64`` ``kernel_id`` (so XLA's persistent
compilation cache hits across process restarts), and invokes ``cuLaunchKernel``.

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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import jax
import numpy as np

from mapgen.analyze.cache import default_cache_dir
from mapgen.sim._cuda_nvrtc import CudaFunction, compile_module, cuda_available

logger = logging.getLogger(__name__)

CUDA_FFI_TARGET: Final[str] = "mapgen_cuda_nvrtc_launch"
CUDA_FFI_PIPELINE_TARGET: Final[str] = "mapgen_cuda_nvrtc_pipeline"
_CUDA_FFI_ENV: Final[str] = "MAPGEN_CUDA_FFI"
_CUDA_FFI_CACHE_ENV: Final[str] = "MAPGEN_CUDA_FFI_CACHE_DIR"
_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "off", "no"})

_FFI_CPP_SOURCE: Final[str] = r"""
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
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

constexpr int kMaxKernels = 256;

struct KernelEntry {
  std::atomic<int64_t> id{0};
  std::atomic<void*> fn{nullptr};
};

struct KernelRegistry {
  std::mutex mu;
  std::atomic<int> count{0};
  KernelEntry entries[kMaxKernels];

  int Register(int64_t kernel_id, void* fn_ptr) {
    if (kernel_id == 0 || fn_ptr == nullptr) return -1;
    std::lock_guard<std::mutex> lock(mu);
    const int n = count.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
      if (entries[i].id.load(std::memory_order_relaxed) == kernel_id) {
        entries[i].fn.store(fn_ptr, std::memory_order_release);
        return 0;
      }
    }
    if (n >= kMaxKernels) return -2;
    entries[n].fn.store(fn_ptr, std::memory_order_relaxed);
    entries[n].id.store(kernel_id, std::memory_order_release);
    count.store(n + 1, std::memory_order_release);
    return 0;
  }

  CUfunction Lookup(int64_t kernel_id) const {
    if (kernel_id == 0) return nullptr;
    const int n = count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
      if (entries[i].id.load(std::memory_order_acquire) == kernel_id) {
        return entries[i].fn.load(std::memory_order_acquire);
      }
    }
    return nullptr;
  }
};

KernelRegistry& GetKernelRegistry() {
  static KernelRegistry registry;
  return registry;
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

constexpr int kMaxBuffers = 512;
constexpr int kMaxParams = 512;
constexpr int kMaxPipelineStages = 32;

}  // namespace

extern "C" int mapgen_cuda_ffi_register_kernel(int64_t kernel_id, uintptr_t fn_ptr) {
  return GetKernelRegistry().Register(kernel_id, reinterpret_cast<void*>(fn_ptr));
}

extern "C" uintptr_t mapgen_cuda_ffi_lookup_kernel(int64_t kernel_id) {
  return reinterpret_cast<uintptr_t>(GetKernelRegistry().Lookup(kernel_id));
}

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

  int64_t kernel_id = 0;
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
      if (name == "kernel_id") {
        ReadInt64Scalar(sc, &kernel_id);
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
  if (kernel_id == 0 || block_x <= 0 || block_y <= 0 || block_z <= 0) {
    return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                     "mapgen_cuda_ffi_launch: invalid kernel_id or block dimensions");
  }

  CUfunction cu_fn = GetKernelRegistry().Lookup(kernel_id);
  if (cu_fn == nullptr) {
    char msg[160];
    std::snprintf(msg, sizeof(msg),
                  "mapgen_cuda_ffi_launch: kernel_id=0x%016llx is not registered",
                  static_cast<unsigned long long>(kernel_id));
    return MakeError(cf->api, XLA_FFI_Error_Code_NOT_FOUND, msg);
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
      cu_fn,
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

extern "C" XLA_FFI_Error* mapgen_cuda_ffi_pipeline_launch(XLA_FFI_CallFrame* cf) {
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
                     "mapgen_cuda_ffi_pipeline_launch only supports EXECUTE stage");
  }

  const int64_t* stage_kernel_ids = nullptr;
  size_t num_stages = 0;
  const int32_t* stage_grid = nullptr;
  size_t stage_grid_len = 0;
  const int32_t* stage_block = nullptr;
  size_t stage_block_len = 0;
  const int32_t* stage_smem = nullptr;
  size_t stage_smem_len = 0;
  const int32_t* stage_buf_counts = nullptr;
  size_t stage_buf_counts_len = 0;
  const int32_t* stage_buf_indices = nullptr;
  size_t stage_buf_indices_len = 0;
  const int32_t* stage_i32_counts = nullptr;
  size_t stage_i32_counts_len = 0;
  const int32_t* stage_f32_counts = nullptr;
  size_t stage_f32_counts_len = 0;
  const int32_t* stage_i64_counts = nullptr;
  size_t stage_i64_counts_len = 0;
  const int32_t* i32_data = nullptr;
  size_t i32_len = 0;
  const float* f32_data = nullptr;
  size_t f32_len = 0;
  const int64_t* i64_data = nullptr;
  size_t i64_len = 0;

  for (int64_t i = 0; i < cf->attrs.size; ++i) {
    if (cf->attrs.types[i] != XLA_FFI_AttrType_ARRAY) continue;
    const XLA_FFI_ByteSpan* name_span = cf->attrs.names[i];
    std::string_view name(name_span->ptr, name_span->len);
    const auto* arr = static_cast<const XLA_FFI_Array*>(cf->attrs.attrs[i]);
    if (name == "stage_kernel_ids" && arr->dtype == XLA_FFI_DataType_S64) {
      stage_kernel_ids = static_cast<const int64_t*>(arr->data);
      num_stages = arr->size;
    } else if (name == "stage_grid" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_grid = static_cast<const int32_t*>(arr->data);
      stage_grid_len = arr->size;
    } else if (name == "stage_block" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_block = static_cast<const int32_t*>(arr->data);
      stage_block_len = arr->size;
    } else if (name == "stage_smem" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_smem = static_cast<const int32_t*>(arr->data);
      stage_smem_len = arr->size;
    } else if (name == "stage_buf_counts" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_buf_counts = static_cast<const int32_t*>(arr->data);
      stage_buf_counts_len = arr->size;
    } else if (name == "stage_buf_indices" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_buf_indices = static_cast<const int32_t*>(arr->data);
      stage_buf_indices_len = arr->size;
    } else if (name == "stage_i32_counts" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_i32_counts = static_cast<const int32_t*>(arr->data);
      stage_i32_counts_len = arr->size;
    } else if (name == "stage_f32_counts" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_f32_counts = static_cast<const int32_t*>(arr->data);
      stage_f32_counts_len = arr->size;
    } else if (name == "stage_i64_counts" && arr->dtype == XLA_FFI_DataType_S32) {
      stage_i64_counts = static_cast<const int32_t*>(arr->data);
      stage_i64_counts_len = arr->size;
    } else if (name == "i32_args" && arr->dtype == XLA_FFI_DataType_S32) {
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

  if (num_stages == 0) return nullptr;
  if (num_stages > static_cast<size_t>(kMaxPipelineStages) ||
      stage_grid_len != num_stages * 3 ||
      stage_block_len != num_stages * 3 ||
      stage_smem_len != num_stages ||
      stage_buf_counts_len != num_stages ||
      stage_i32_counts_len != num_stages ||
      stage_f32_counts_len != num_stages ||
      stage_i64_counts_len != num_stages) {
    return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                     "mapgen_cuda_ffi_pipeline_launch: invalid stage metadata arrays");
  }

  const int64_t num_bufs = cf->args.size + cf->rets.size;
  if (num_bufs > kMaxBuffers) {
    return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                     "mapgen_cuda_ffi_pipeline_launch: too many buffers");
  }

  const CudaDriverApi& cuda = GetCudaDriver();
  if (cuda.launch == nullptr) {
    return MakeError(cf->api, XLA_FFI_Error_Code_UNAVAILABLE,
                     "mapgen_cuda_ffi_pipeline_launch: libcuda.so.1 / cuLaunchKernel unavailable");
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
  CUstream stream = static_cast<CUstream>(stream_args.stream);

  void* all_bufs[kMaxBuffers];
  int total_b = 0;
  for (int64_t i = 0; i < cf->args.size; ++i) {
    all_bufs[total_b++] = static_cast<const XLA_FFI_Buffer*>(cf->args.args[i])->data;
  }
  for (int64_t i = 0; i < cf->rets.size; ++i) {
    all_bufs[total_b++] = static_cast<const XLA_FFI_Buffer*>(cf->rets.rets[i])->data;
  }

  size_t buf_off = 0;
  size_t i32_off = 0;
  size_t f32_off = 0;
  size_t i64_off = 0;
  void* kernel_params[kMaxParams];

  for (size_t s = 0; s < num_stages; ++s) {
    const int32_t nb = stage_buf_counts[s];
    const int32_t ni32 = stage_i32_counts[s];
    const int32_t nf32 = stage_f32_counts[s];
    const int32_t ni64 = stage_i64_counts[s];
    if (nb < 0 || ni32 < 0 || nf32 < 0 || ni64 < 0 ||
        buf_off + static_cast<size_t>(nb) > stage_buf_indices_len ||
        i32_off + static_cast<size_t>(ni32) > i32_len ||
        f32_off + static_cast<size_t>(nf32) > f32_len ||
        i64_off + static_cast<size_t>(ni64) > i64_len ||
        nb + ni32 + nf32 + ni64 > kMaxParams) {
      return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                       "mapgen_cuda_ffi_pipeline_launch: stage parameter count out of bounds");
    }

    const int32_t gx = stage_grid[s * 3 + 0];
    const int32_t gy = stage_grid[s * 3 + 1];
    const int32_t gz = stage_grid[s * 3 + 2];
    const int32_t bx = stage_block[s * 3 + 0];
    const int32_t by = stage_block[s * 3 + 1];
    const int32_t bz = stage_block[s * 3 + 2];
    const int32_t smem = stage_smem[s];

    if (gx > 0 && gy > 0 && gz > 0) {
      if (bx <= 0 || by <= 0 || bz <= 0 || smem < 0) {
        return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                         "mapgen_cuda_ffi_pipeline_launch: invalid block or shared_mem size");
      }
      const int64_t kid = stage_kernel_ids[s];
      CUfunction cu_fn = GetKernelRegistry().Lookup(kid);
      if (cu_fn == nullptr) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "mapgen_cuda_ffi_pipeline_launch: stage %zu kernel_id=0x%016llx not registered",
                      s, static_cast<unsigned long long>(kid));
        return MakeError(cf->api, XLA_FFI_Error_Code_NOT_FOUND, msg);
      }

      int p = 0;
      for (int32_t k = 0; k < nb; ++k) {
        const int32_t bi = stage_buf_indices[buf_off + static_cast<size_t>(k)];
        if (bi < 0 || bi >= total_b) {
          return MakeError(cf->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                           "mapgen_cuda_ffi_pipeline_launch: buffer index out of bounds");
        }
        kernel_params[p++] = &all_bufs[bi];
      }
      for (int32_t k = 0; k < ni32; ++k) {
        kernel_params[p++] = const_cast<void*>(static_cast<const void*>(&i32_data[i32_off + static_cast<size_t>(k)]));
      }
      for (int32_t k = 0; k < nf32; ++k) {
        kernel_params[p++] = const_cast<void*>(static_cast<const void*>(&f32_data[f32_off + static_cast<size_t>(k)]));
      }
      for (int32_t k = 0; k < ni64; ++k) {
        kernel_params[p++] = const_cast<void*>(static_cast<const void*>(&i64_data[i64_off + static_cast<size_t>(k)]));
      }

      CUresult status = cuda.launch(
          cu_fn,
          static_cast<unsigned int>(gx),
          static_cast<unsigned int>(gy),
          static_cast<unsigned int>(gz),
          static_cast<unsigned int>(bx),
          static_cast<unsigned int>(by),
          static_cast<unsigned int>(bz),
          static_cast<unsigned int>(smem),
          stream,
          kernel_params,
          nullptr);
      if (status != 0) {
        const char* err_name = nullptr;
        if (cuda.get_error_name != nullptr) {
          cuda.get_error_name(status, &err_name);
        }
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "mapgen_cuda_ffi_pipeline_launch: stage %zu cuLaunchKernel failed: %s (code=%d)",
                      s, err_name != nullptr ? err_name : "UNKNOWN", status);
        return MakeError(cf->api, XLA_FFI_Error_Code_INTERNAL, msg);
      }
    }

    buf_off += static_cast<size_t>(nb);
    i32_off += static_cast<size_t>(ni32);
    f32_off += static_cast<size_t>(nf32);
    i64_off += static_cast<size_t>(ni64);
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
    h.update(b"mapgen_cuda_ffi_v4\n")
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
            lib = ctypes.CDLL(str(so_path))
            lib.mapgen_cuda_ffi_register_kernel.argtypes = [ctypes.c_int64, ctypes.c_size_t]
            lib.mapgen_cuda_ffi_register_kernel.restype = ctypes.c_int
            lib.mapgen_cuda_ffi_lookup_kernel.argtypes = [ctypes.c_int64]
            lib.mapgen_cuda_ffi_lookup_kernel.restype = ctypes.c_size_t
            _STATE.lib_handle = lib
        return _STATE.lib_handle


def ensure_ffi_registered() -> str:
    """Register :data:`CUDA_FFI_TARGET` and :data:`CUDA_FFI_PIPELINE_TARGET` on ``CUDA`` (idempotent)."""
    if _STATE.registered:
        return CUDA_FFI_TARGET
    lib = load_ffi_library()
    with _STATE.lock:
        if _STATE.registered:
            return CUDA_FFI_TARGET
        for target_name, sym_name in (
            (CUDA_FFI_TARGET, "mapgen_cuda_ffi_launch"),
            (CUDA_FFI_PIPELINE_TARGET, "mapgen_cuda_ffi_pipeline_launch"),
        ):
            sym = getattr(lib, sym_name)
            addr = ctypes.cast(sym, ctypes.c_void_p).value
            if not addr:
                raise RuntimeError(f"Failed to resolve {sym_name} symbol address")
            capsule = jax.ffi.pycapsule(addr)
            jax.ffi.register_ffi_target(target_name, capsule, platform="CUDA", api_version=1)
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


def stable_kernel_id(
    source: str,
    kernel_name: str,
    nvrtc_options: Sequence[str] = (),
) -> int:
    """Return a deterministic, non-zero signed int64 ID for a compiled NVRTC kernel.

    Derived solely from ``(kernel_name, nvrtc_options, source)`` via SHA-256 so the
    XLA FFI ``kernel_id`` attribute is identical across independent Python processes
    regardless of module import order or runtime ``CUfunction`` pointer addresses.
    """
    h = hashlib.sha256()
    h.update(b"mapgen_cuda_kernel_v1\0")
    h.update(kernel_name.encode("utf-8"))
    h.update(b"\0")
    for opt in nvrtc_options:
        h.update(opt.encode("utf-8"))
        h.update(b"\0")
    h.update(source.encode("utf-8"))
    val = int.from_bytes(h.digest()[:8], byteorder="little", signed=True)
    return 1 if val == 0 else val


def register_ffi_kernel(kernel_id: int, fn_ptr: int) -> None:
    """Register a process-local ``CUfunction`` pointer under a stable ``kernel_id``."""
    if kernel_id == 0:
        raise ValueError("kernel_id must be non-zero")
    if fn_ptr <= 0:
        raise ValueError(f"fn_ptr must be a non-null pointer address, got {fn_ptr}")
    lib = load_ffi_library()
    rc = int(lib.mapgen_cuda_ffi_register_kernel(int(kernel_id), int(fn_ptr)))
    if rc == -2:
        raise RuntimeError("CUDA FFI kernel registry is full (max 256 kernels)")
    if rc != 0:
        raise RuntimeError(f"Failed to register CUDA FFI kernel_id={kernel_id} (rc={rc})")


def lookup_ffi_kernel(kernel_id: int) -> int:
    """Look up the registered ``CUfunction`` pointer address for ``kernel_id`` (0 if missing)."""
    lib = load_ffi_library()
    return int(lib.mapgen_cuda_ffi_lookup_kernel(int(kernel_id)))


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
    input_output_aliases: Mapping[int, int] | None = None,
) -> Callable[..., Any]:
    """Compile NVRTC ``kernel_name`` and return a JAX ``ffi_call`` launcher for it.

    Kernel parameter order in CUDA C++ must be:
    ``(in_bufs..., out_bufs..., i32_args..., f32_args..., i64_args...)``.
    """
    target = ensure_ffi_registered()
    mod = compile_module(source, (kernel_name,), options=nvrtc_options)
    fn_ptr = _cuda_fn_ptr(mod[kernel_name])
    kernel_id = stable_kernel_id(source, kernel_name, nvrtc_options)
    register_ffi_kernel(kernel_id, fn_ptr)
    gx, gy, gz = (int(grid), 1, 1) if isinstance(grid, int) else (int(grid[0]), int(grid[1]), int(grid[2]))
    bx, by, bz = (int(block), 1, 1) if isinstance(block, int) else (int(block[0]), int(block[1]), int(block[2]))

    attrs: dict[str, Any] = {
        "kernel_id": np.int64(kernel_id),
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

    ffi_kwargs: dict[str, Any] = {"vmap_method": vmap_method}
    if input_output_aliases:
        ffi_kwargs["input_output_aliases"] = dict(input_output_aliases)
    call = jax.ffi.ffi_call(target, result_shape_dtypes, **ffi_kwargs)

    def _invoke(*inputs: jax.Array) -> Any:
        return call(*inputs, **attrs)

    return _invoke


@dataclass(frozen=True)
class CudaPipelineStage:
    """Single kernel launch stage inside a multi-kernel :func:`make_cuda_ffi_pipeline` call.

    ``buf_indices`` selects device pointers from the unified ``[inputs..., outputs...]``
    buffer table passed to the enclosing ``jax.ffi.ffi_call`` node, so stage ``s+1`` can
    consume output buffers written by stage ``s`` directly on the same CUDA stream.
    """

    source: str
    kernel_name: str
    grid: int | tuple[int, int, int]
    block: int | tuple[int, int, int]
    buf_indices: tuple[int, ...]
    shared_mem: int = 0
    i32_args: tuple[int, ...] = ()
    f32_args: tuple[float, ...] = ()
    i64_args: tuple[int, ...] = ()
    nvrtc_options: tuple[str, ...] = ()


def make_cuda_ffi_pipeline(
    stages: Sequence[CudaPipelineStage],
    result_shape_dtypes: Any,
    *,
    vmap_method: str | None = "sequential",
    input_output_aliases: Mapping[int, int] | None = None,
) -> Callable[..., Any]:
    """Compile all NVRTC stages and return a single opaque ``jax.ffi.ffi_call`` launcher.

    Executes every stage back-to-back on XLA's active ``CUstream`` inside one
    command-buffer-compatible C++ handler, eliminating all XLA glue between kernels.
    """
    ensure_ffi_registered()
    kernel_ids: list[int] = []
    grids: list[int] = []
    blocks: list[int] = []
    smems: list[int] = []
    buf_counts: list[int] = []
    buf_indices: list[int] = []
    i32_counts: list[int] = []
    f32_counts: list[int] = []
    i64_counts: list[int] = []
    all_i32: list[int] = []
    all_f32: list[float] = []
    all_i64: list[int] = []

    for st in stages:
        mod = compile_module(st.source, (st.kernel_name,), options=st.nvrtc_options)
        fn_ptr = _cuda_fn_ptr(mod[st.kernel_name])
        kid = stable_kernel_id(st.source, st.kernel_name, st.nvrtc_options)
        register_ffi_kernel(kid, fn_ptr)
        kernel_ids.append(kid)
        gx, gy, gz = (
            (int(st.grid), 1, 1) if isinstance(st.grid, int) else (int(st.grid[0]), int(st.grid[1]), int(st.grid[2]))
        )
        bx, by, bz = (
            (int(st.block), 1, 1)
            if isinstance(st.block, int)
            else (int(st.block[0]), int(st.block[1]), int(st.block[2]))
        )
        grids.extend((gx, gy, gz))
        blocks.extend((bx, by, bz))
        smems.append(int(st.shared_mem))
        buf_counts.append(len(st.buf_indices))
        buf_indices.extend(int(i) for i in st.buf_indices)
        i32_counts.append(len(st.i32_args))
        f32_counts.append(len(st.f32_args))
        i64_counts.append(len(st.i64_args))
        all_i32.extend(int(v) for v in st.i32_args)
        all_f32.extend(float(v) for v in st.f32_args)
        all_i64.extend(int(v) for v in st.i64_args)

    attrs: dict[str, Any] = {
        "stage_kernel_ids": np.asarray(kernel_ids, dtype=np.int64),
        "stage_grid": np.asarray(grids, dtype=np.int32),
        "stage_block": np.asarray(blocks, dtype=np.int32),
        "stage_smem": np.asarray(smems, dtype=np.int32),
        "stage_buf_counts": np.asarray(buf_counts, dtype=np.int32),
        "stage_buf_indices": np.asarray(buf_indices, dtype=np.int32),
        "stage_i32_counts": np.asarray(i32_counts, dtype=np.int32),
        "stage_f32_counts": np.asarray(f32_counts, dtype=np.int32),
        "stage_i64_counts": np.asarray(i64_counts, dtype=np.int32),
    }
    if all_i32:
        attrs["i32_args"] = np.asarray(all_i32, dtype=np.int32)
    if all_f32:
        attrs["f32_args"] = np.asarray(all_f32, dtype=np.float32)
    if all_i64:
        attrs["i64_args"] = np.asarray(all_i64, dtype=np.int64)

    call = jax.ffi.ffi_call(
        CUDA_FFI_PIPELINE_TARGET,
        result_shape_dtypes,
        vmap_method=vmap_method,
        input_output_aliases=dict(input_output_aliases) if input_output_aliases else None,
    )

    def _invoke(*inputs: jax.Array) -> Any:
        return call(*inputs, **attrs)

    return _invoke


__all__ = [
    "CUDA_FFI_PIPELINE_TARGET",
    "CUDA_FFI_TARGET",
    "CudaPipelineStage",
    "build_ffi_library",
    "cuda_ffi_available",
    "detect_cxx_compiler",
    "ensure_ffi_registered",
    "ffi_cache_dir",
    "load_ffi_library",
    "lookup_ffi_kernel",
    "make_cuda_ffi_call",
    "make_cuda_ffi_pipeline",
    "register_ffi_kernel",
    "stable_kernel_id",
]
