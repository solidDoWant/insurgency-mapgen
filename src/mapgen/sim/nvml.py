"""Reads the GPU's memory and use through one NVML session per process.

Every `nvidia-smi` process started inside WSL leaks driver memory that only a GPU restart frees, so no code
here starts one. The session opens on the first query and closes at exit. When NVML is missing or fails, every
query answers `None` and the session is not tried again.
"""

from __future__ import annotations

import atexit
import contextlib
import threading
from dataclasses import dataclass
from typing import Any, Final

_STATE: Final[dict[str, Any]] = {"module": None, "failed": False}
_LOCK: Final = threading.Lock()


@dataclass(frozen=True)
class GpuReading:
    """One device's memory in MiB and its utilisation in percent."""

    memory_used_mb: int
    memory_total_mb: int
    utilisation: int


def _open() -> Any | None:
    """The `pynvml` module with its session open, or `None` when there is no NVML."""
    if _STATE["module"] is not None:
        return _STATE["module"]
    if _STATE["failed"]:
        return None
    try:
        import pynvml  # type: ignore[import-untyped]  # noqa: PLC0415

        pynvml.nvmlInit()
    except Exception:  # no library, no driver or a failed init all mean no figure
        _STATE["failed"] = True
        return None
    _STATE["module"] = pynvml
    atexit.register(close)
    return pynvml


def close() -> None:
    """End the session (it runs at exit); a later query opens a new one."""
    with _LOCK:
        module = _STATE["module"]
        _STATE["module"] = None
        if module is not None:
            with contextlib.suppress(Exception):
                module.nvmlShutdown()


def read_gpu(index: int = 0) -> GpuReading | None:
    """The reading of GPU `index`, or `None` when NVML cannot answer."""
    with _LOCK:
        module = _open()
        if module is None:
            return None
        try:
            handle = module.nvmlDeviceGetHandleByIndex(index)
            memory = module.nvmlDeviceGetMemoryInfo(handle)
            rates = module.nvmlDeviceGetUtilizationRates(handle)
            return GpuReading(int(memory.used) // 2**20, int(memory.total) // 2**20, int(rates.gpu))
        except Exception:  # a bad index or a lost device means no figure
            return None
