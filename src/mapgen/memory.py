"""The memory a process may still use: the budget that sizes batched work (fit chunks, parallel compiles).

Inside a pod the cgroup limit applies (`memory.max` minus `memory.current`; `max` means no limit), otherwise
the host's `MemAvailable`. On a GPU the device's free memory also bounds the budget. A share of it
(`HEADROOM`) is kept back for what the estimate misses."""

from __future__ import annotations

import os
import resource
from pathlib import Path
from typing import Final

CGROUP: Final = Path("/sys/fs/cgroup")
MEMINFO: Final = Path("/proc/meminfo")
HEADROOM: Final = 0.2


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def process_memory_bytes(status: Path = Path("/proc/self/status")) -> dict[str, int]:
    """The process's resident memory in bytes: `rss_bytes` (all of it) and `rss_anon_bytes` (without the file
    pages, which the kernel can drop). Empty where the file or the lines are missing."""
    try:
        lines = status.read_text().splitlines()
    except OSError:
        return {}
    names = {"VmRSS": "rss_bytes", "RssAnon": "rss_anon_bytes"}
    found: dict[str, int] = {}
    for line in lines:
        name, _, rest = line.partition(":")
        fields = rest.split()
        if name in names and fields and fields[0].isdigit():
            found[names[name]] = int(fields[0]) * 1024
    return found


def cgroup_free_bytes(cgroup: Path = CGROUP) -> int | None:
    """`memory.max` minus `memory.current` of the cgroup, or None without a limit (`max`) or a cgroup."""
    limit = _read_int(cgroup / "memory.max")
    current = _read_int(cgroup / "memory.current")
    if limit is None or current is None:
        return None
    return max(0, limit - current)


def meminfo_available_bytes(meminfo: Path = MEMINFO) -> int | None:
    """`MemAvailable` of `/proc/meminfo` in bytes, or None when the file or the line is missing."""
    try:
        lines = meminfo.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        name, _, rest = line.partition(":")
        fields = rest.split()
        if name == "MemAvailable" and fields and fields[0].isdigit():
            return int(fields[0]) * 1024
    return None


def device_free_bytes() -> int | None:
    """Free memory of the first JAX device when it reports it (a GPU), else None (the CPU backend)."""
    import jax  # noqa: PLC0415

    stats = jax.devices()[0].memory_stats()
    if not stats or "bytes_limit" not in stats:
        return None
    return max(0, int(stats["bytes_limit"]) - int(stats.get("bytes_in_use", 0)))


def memory_budget(
    *,
    cgroup: Path = CGROUP,
    meminfo: Path = MEMINFO,
    device_free: int | None = None,
    headroom: float = HEADROOM,
) -> int:
    """The bytes new work may use: the cgroup's free memory, else `MemAvailable`, bounded by `device_free`
    when given, less `headroom` of it. Zero when nothing can be read."""
    free = cgroup_free_bytes(cgroup)
    if free is None:
        free = meminfo_available_bytes(meminfo)
    if device_free is not None:
        free = device_free if free is None else min(free, device_free)
    return int(max(0, free or 0) * (1.0 - headroom))


def resident_bytes() -> int:
    """The resident memory of the process now (`/proc/self/statm`), or its peak when that file is missing."""
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, IndexError, ValueError):
        return peak_bytes()
    return pages * os.sysconf("SC_PAGE_SIZE")


def peak_bytes() -> int:
    """The peak resident memory of the process so far (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def device_memory_stats() -> dict[str, int]:
    """The integer memory counters the first JAX device reports (bytes in use, peak, pinned or host allocator
    bytes where it has them), by their JAX names; empty on a backend that reports none (the CPU)."""
    import jax  # noqa: PLC0415

    device = jax.devices()[0]
    stats = device.memory_stats() if hasattr(device, "memory_stats") else None
    keep = ("bytes_in_use", "peak_bytes_in_use", "pinned_host_bytes_in_use", "host_bytes_in_use")
    return {k: int(v) for k, v in sorted((stats or {}).items()) if k in keep and isinstance(v, int)}


def device_usage() -> tuple[int, int] | None:
    """The memory in use on the first JAX device now and its peak so far, in bytes, when the device reports
    them (a GPU), else None (the CPU backend, whose arrays are in the process's resident memory)."""
    import jax  # noqa: PLC0415

    stats = jax.devices()[0].memory_stats()
    if not stats or "bytes_in_use" not in stats or "peak_bytes_in_use" not in stats:
        return None
    return int(stats["bytes_in_use"]), int(stats["peak_bytes_in_use"])
