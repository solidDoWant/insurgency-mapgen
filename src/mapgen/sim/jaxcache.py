"""JAX's persistent compilation cache for the simulator.

Compiling the batch loop takes seconds, often longer than playing a small batch. Exams, `confirm` and
renders play small batches again and again, so the compiled programs are kept on disk and later runs
load them instead of compiling again.

JAX keys each entry on the program itself, the compile options, the backend and the jax and jaxlib
versions, so a code change that alters a program gives it a new entry; an entry from older code is
never used for a different program. A loaded program is the same executable, so the rounds it plays
are the same bytes.

JAX reads the directory once, at the first compile of the process, so `configure` runs when the
simulator's JAX modules are imported.

Several processes can use one directory at the same time, so `configure` also installs `ProgramStore`, and
`prune` keeps the directory under a size. JAX's own limit is slower: with it, every write reads the use time of every
stored program, under a lock that every read takes too.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import Final

import jax
from jax._src import compilation_cache
from jax._src.lru_cache import LRUCache

from mapgen.analyze.cache import default_cache_dir

logger = logging.getLogger(__name__)

JAX_CACHE_ENV: Final = "MAPGEN_JAX_CACHE"
# JAX's own variable for the directory; a directory set through it is kept.
JAX_OWN_ENV: Final = "JAX_COMPILATION_CACHE_DIR"


def jax_cache_dir() -> Path:
    """The cache directory: `MAPGEN_JAX_CACHE`, else `JAX_COMPILATION_CACHE_DIR`, else `jax` in the mapgen cache."""
    for name in (JAX_CACHE_ENV, JAX_OWN_ENV):
        value = os.environ.get(name, "")
        if value:
            return Path(value)
    return default_cache_dir() / "jax"


class ProgramStore(LRUCache):  # type: ignore[misc, unused-ignore]  # JAX has no types for it
    """JAX's directory of compiled programs. Without JAX's size limit a program appears whole or not at all: JAX writes
    the file in place, and one that a stopped process left half written would be a miss for ever, because JAX never
    replaces a file. A read also marks the program as used, for `prune`. With JAX's limit it is JAX's own store."""

    def _program(self, key: str) -> Path:
        return Path(str(self.path)) / f"{key}{PROGRAM_SUFFIX}"

    def get(self, key: str) -> bytes | None:
        if self.eviction_enabled:
            kept: bytes | None = super().get(key)
            return kept
        program = self._program(key)
        try:
            value = program.read_bytes()
        except FileNotFoundError:
            return None
        with contextlib.suppress(OSError):  # pruned meanwhile, or a directory that this user can only read
            os.utime(program)
        return value

    def put(self, key: str, value: bytes) -> None:
        if self.eviction_enabled:
            super().put(key, value)
            return
        program = self._program(key)
        if program.exists():
            return
        part = program.with_name(f"{key}.{os.getpid()}.{threading.get_ident()}{_PART_SUFFIX}")
        try:
            part.write_bytes(value)
            part.replace(program)
        except OSError:
            return
        finally:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)


PROGRAM_SUFFIX: Final = "-cache"  # JAX's own name for a program's file
_PART_SUFFIX: Final = ".part"
_PART_SECONDS: Final = 3600.0  # a part file this old belongs to a process that was stopped


def prune(directory: Path, limit_bytes: int) -> int:
    """Drop the programs in `directory` that were not used for the longest time until the rest take at most
    `limit_bytes`, and what stopped processes left half written; the number of programs dropped. Safe while other
    processes read and write there: what they use is the newest."""
    programs: list[tuple[float, int, Path]] = []
    for path in directory.iterdir():
        with contextlib.suppress(FileNotFoundError):
            stat = path.stat()
            if path.name.endswith(PROGRAM_SUFFIX):
                programs.append((stat.st_mtime, stat.st_size, path))
            elif path.name.endswith(_PART_SUFFIX) and time.time() - stat.st_mtime > _PART_SECONDS:
                path.unlink()
    over = sum(size for _, size, _ in programs) - limit_bytes
    dropped = 0
    for _, size, path in sorted(programs):
        if over <= 0:
            break
        path.unlink(missing_ok=True)
        over -= size
        dropped += 1
    return dropped


def configure() -> Path | None:
    """Point JAX's persistent compilation cache at `jax_cache_dir()`, and keep its programs in a `ProgramStore`.

    Returns the configured cache directory, or `None` when the directory cannot be created or read (never raises on
    read-only or unavailable paths).
    """
    target = jax_cache_dir()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("JAX compilation cache directory %s is unavailable; running without persistent cache", target)
        return None
    if not os.access(target, os.R_OK):
        logger.warning("JAX compilation cache directory %s is not readable; running without persistent cache", target)
        return None
    setattr(compilation_cache, "LRUCache", ProgramStore)  # noqa: B010 - the types take no other class here
    jax.config.update("jax_compilation_cache_dir", str(target))
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    return target


_HIT_EVENT: Final = "/jax/compilation_cache/cache_hits"
_MISS_EVENT: Final = "/jax/compilation_cache/cache_misses"
_counts = {"hits": 0, "misses": 0}
_listening = False


def _on_event(event: str, **_: object) -> None:
    if event == _HIT_EVENT:
        _counts["hits"] += 1
    elif event == _MISS_EVENT:
        _counts["misses"] += 1


def count_cache_events() -> None:
    """Start counting the compilation cache's hits and misses from JAX's own monitoring events (once)."""
    global _listening  # noqa: PLW0603
    if not _listening:
        _listening = True
        jax.monitoring.register_event_listener(_on_event)


def cache_summary() -> str:
    """One line: the cache folder and the hits and misses counted since `count_cache_events`."""
    return (
        f"JAX compilation cache {jax_cache_dir()}: {_counts['hits']} hits, {_counts['misses']} misses"
        " (a miss compiled the program and stored it)"
    )


_COMPILE_EVENT: Final = "/jax/core/compile/backend_compile_duration"
_compiled: list[tuple[str, float]] = []
_compiled_total = 0
_timing = False


def _on_duration(event: str, duration_secs: float, **kwargs: str | int) -> None:
    global _compiled_total  # noqa: PLW0603
    if event == _COMPILE_EVENT:
        _compiled_total += 1
        _compiled.append((str(kwargs.get("fun_name", "?")), float(duration_secs)))


def count_compiles() -> None:
    """Start recording every backend compile (its function name and seconds) from JAX's monitoring events (once)."""
    global _timing  # noqa: PLW0603
    if not _timing:
        _timing = True
        jax.monitoring.register_event_duration_secs_listener(_on_duration)


def compiles_so_far() -> int:
    """How many backend compiles have run in this process (`drain_compiles` does not reset it)."""
    return _compiled_total


def drain_compiles() -> dict[str, object]:
    """The compiles since the last call, as the `compiles`, `compile_seconds` and `compiled` keys of a timing line
    (the function names, sorted, each with its count), and forget them. Empty when nothing compiled."""
    taken, _compiled[:] = list(_compiled), []
    if not taken:
        return {}
    names: dict[str, int] = {}
    for name, _seconds in taken:
        names[name] = names.get(name, 0) + 1
    return {
        "compiles": len(taken),
        "compile_seconds": round(sum(s for _n, s in taken), 3),
        "compiled": {name: names[name] for name in sorted(names)},
    }


count_compiles()  # from import on, so the compiles before the first log line are counted too
