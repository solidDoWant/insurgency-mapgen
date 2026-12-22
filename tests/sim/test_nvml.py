"""The GPU is read through one NVML session and never through a subprocess."""

from __future__ import annotations

import subprocess
import sys
import types
from typing import Any

import jax
import pytest

from mapgen.sim import nvml, trainer


class FakeNvml(types.SimpleNamespace):
    def __init__(self) -> None:
        super().__init__(inits=0, shutdowns=0)
        self.nvmlInit = self._init
        self.nvmlShutdown = self._shutdown
        self.nvmlDeviceGetHandleByIndex = lambda i: i
        self.nvmlDeviceGetMemoryInfo = lambda _h: types.SimpleNamespace(used=3 * 2**20, total=10 * 2**20)
        self.nvmlDeviceGetUtilizationRates = lambda _h: types.SimpleNamespace(gpu=42)

    def _init(self) -> None:
        self.inits += 1

    def _shutdown(self) -> None:
        self.shutdowns += 1


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeNvml:
    module = FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", module)
    monkeypatch.setitem(nvml._STATE, "module", None)
    monkeypatch.setitem(nvml._STATE, "failed", False)
    return module


def _forbid_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a subprocess was started")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


def test_many_reads_share_one_session(fake: FakeNvml) -> None:
    readings = [nvml.read_gpu(0) for _ in range(5)]
    assert readings[0] == nvml.GpuReading(3, 10, 42)
    assert fake.inits == 1
    nvml.close()
    assert fake.shutdowns == 1


def test_a_failed_init_is_not_retried(fake: FakeNvml) -> None:
    def broken() -> None:
        fake.inits += 1
        raise RuntimeError("no driver")

    fake.nvmlInit = broken  # ty: ignore[invalid-assignment]
    assert nvml.read_gpu(0) is None
    assert nvml.read_gpu(0) is None
    assert fake.inits == 1


def test_device_usage_starts_no_process(fake: FakeNvml, monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_processes(monkeypatch)

    class Device:
        platform = "gpu"
        id = 0

        def memory_stats(self) -> dict[str, int]:
            return {"peak_bytes_in_use": 7}

    monkeypatch.setattr(jax, "devices", lambda: [Device()])
    assert trainer.device_usage() == {"device_memory_peak_bytes": 7, "device_use_percent": 42.0}
