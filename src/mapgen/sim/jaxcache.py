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
