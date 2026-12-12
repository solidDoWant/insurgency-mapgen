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
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

import jax

from mapgen.analyze.cache import default_cache_dir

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


def configure() -> None:
    """Point JAX's persistent compilation cache at `jax_cache_dir()`."""
    jax.config.update("jax_compilation_cache_dir", str(jax_cache_dir()))  # type: ignore[no-untyped-call]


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
