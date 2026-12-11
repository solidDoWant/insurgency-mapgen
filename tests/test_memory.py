"""The memory budget read from a fake cgroup folder and a fake meminfo."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.memory import memory_budget

GIB = 1024**3


def _cgroup(tmp_path: Path, limit: str, current: int) -> Path:
    folder = tmp_path / "cgroup"
    folder.mkdir()
    (folder / "memory.max").write_text(f"{limit}\n")
    (folder / "memory.current").write_text(f"{current}\n")
    return folder


def _meminfo(tmp_path: Path, available_kib: int) -> Path:
    path = tmp_path / "meminfo"
    path.write_text(f"MemTotal:       16000000 kB\nMemFree:          100000 kB\nMemAvailable:   {available_kib} kB\n")
    return path


def test_a_pod_budget_is_the_cgroup_limit_less_its_use_and_the_headroom(tmp_path: Path) -> None:
    cgroup = _cgroup(tmp_path, str(16 * GIB), 6 * GIB)
    assert memory_budget(cgroup=cgroup, meminfo=_meminfo(tmp_path, 1024)) == int(10 * GIB * 0.8)


def test_a_cgroup_without_a_limit_falls_back_to_the_available_memory(tmp_path: Path) -> None:
    cgroup = _cgroup(tmp_path, "max", 6 * GIB)
    assert memory_budget(cgroup=cgroup, meminfo=_meminfo(tmp_path, 4 * 1024 * 1024)) == int(4 * GIB * 0.8)


def test_without_a_cgroup_the_budget_is_the_available_memory(tmp_path: Path) -> None:
    assert memory_budget(cgroup=tmp_path / "none", meminfo=_meminfo(tmp_path, 1024)) == int(1024 * 1024 * 0.8)


def test_a_cgroup_over_its_limit_has_no_budget(tmp_path: Path) -> None:
    cgroup = _cgroup(tmp_path, str(GIB), 2 * GIB)
    assert memory_budget(cgroup=cgroup, meminfo=_meminfo(tmp_path, 1024 * 1024)) == 0


@pytest.mark.parametrize(("device_gib", "expected_gib"), [(2, 2), (20, 10)])
def test_the_device_free_memory_bounds_the_budget(tmp_path: Path, device_gib: int, expected_gib: int) -> None:
    cgroup = _cgroup(tmp_path, str(16 * GIB), 6 * GIB)
    budget = memory_budget(cgroup=cgroup, meminfo=tmp_path / "none", device_free=device_gib * GIB)
    assert budget == int(expected_gib * GIB * 0.8)
