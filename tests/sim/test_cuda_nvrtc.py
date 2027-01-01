"""Unit tests for the NVRTC + CUDA Driver API helper (`mapgen.sim._cuda_nvrtc`)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import _cuda_nvrtc as cuda_nvrtc


def test_cuda_available_respects_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """`MAPGEN_SIM_DEVICE=cpu` and `MAPGEN_CUDA_NVRTC=0` disable NVRTC cleanly without error."""
    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    assert cuda_nvrtc.cuda_available() is False

    monkeypatch.delenv("MAPGEN_SIM_DEVICE", raising=False)
    for falsy in ("0", "false", "off", "no", "FALSE"):
        monkeypatch.setenv("MAPGEN_CUDA_NVRTC", falsy)
        assert cuda_nvrtc.cuda_available() is False


def test_runtime_graceful_fallback_when_libcuda_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing `libcuda.so.1` returns `available() == False` without raising."""
    monkeypatch.delenv("MAPGEN_SIM_DEVICE", raising=False)
    monkeypatch.delenv("MAPGEN_CUDA_NVRTC", raising=False)
    rt = cuda_nvrtc._CudaRuntime()

    def _raise_oserror(name: str, *_: Any, **__: Any) -> Any:
        raise OSError(f"cannot open {name}")

    monkeypatch.setattr(ctypes, "CDLL", _raise_oserror)
    assert rt.available() is False
    with pytest.raises(cuda_nvrtc.CudaError):
        rt.ensure_context()


def test_zero_byte_device_buffer_is_cpu_safe() -> None:
    """Zero-byte `DeviceBuffer` allocates and frees without touching CUDA."""
    with cuda_nvrtc.DeviceBuffer(0) as buf:
        assert buf.nbytes == 0
        assert buf.ptr == 0
        buf.zero()
        arr = buf.to_array(np.float64, (0,))
        assert arr.shape == (0,)
        assert arr.dtype == np.float64
    buf.free()


def test_pack_arg_supports_buffers_and_explicit_scalars() -> None:
    """`_pack_arg` packs buffers, ctypes scalars, and numpy scalars, and rejects bare Python ints."""
    buf = cuda_nvrtc.DeviceBuffer(0)
    assert isinstance(cuda_nvrtc._pack_arg(buf), ctypes.c_uint64)
    assert isinstance(cuda_nvrtc._pack_arg(ctypes.c_int32(7)), ctypes.c_int32)
    assert isinstance(cuda_nvrtc._pack_arg(np.int32(-3)), ctypes.c_int32)
    assert isinstance(cuda_nvrtc._pack_arg(np.uint32(3)), ctypes.c_uint32)
    assert isinstance(cuda_nvrtc._pack_arg(np.int64(-9)), ctypes.c_int64)
    assert isinstance(cuda_nvrtc._pack_arg(np.uint64(9)), ctypes.c_uint64)
    assert isinstance(cuda_nvrtc._pack_arg(np.float32(1.5)), ctypes.c_float)
    assert isinstance(cuda_nvrtc._pack_arg(np.float64(2.5)), ctypes.c_double)

    with pytest.raises(TypeError, match="Unsupported kernel argument type"):
        cuda_nvrtc._pack_arg(42)


def test_nvrtc_cache_dir_creates_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`nvrtc_cache_dir()` creates the `nvrtc` subdirectory under `default_cache_dir()`."""
    monkeypatch.setattr(cuda_nvrtc, "default_cache_dir", lambda: tmp_path)
    out = cuda_nvrtc.nvrtc_cache_dir()
    assert out == tmp_path / "nvrtc"
    assert out.is_dir()
