"""The simulator keeps its compiled programs in JAX's persistent cache, and a cached program plays the same bytes."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.sim.jaxcache import jax_cache_dir
from tests.sim.test_play_loop import PLAYED_SHA256

# Plays the corridor rounds of `PLAYED_SHA256` in a fresh process, so the cache is read from disk, never
# from memory, then prints their digest and the persistent cache's hits.
_PLAY = """
import jax.monitoring
hits = []
jax.monitoring.register_event_listener(
    lambda event, **_: hits.append(event) if event == "/jax/compilation_cache/cache_hits" else None
)
from tests.sim.test_play_loop import _played_digest
print(_played_digest(), len(hits))
"""


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"MAPGEN_JAX_CACHE": "/a", "JAX_COMPILATION_CACHE_DIR": "/b", "MAPGEN_CACHE_DIR": "/c"}, Path("/a")),
        ({"JAX_COMPILATION_CACHE_DIR": "/b", "MAPGEN_CACHE_DIR": "/c"}, Path("/b")),
        ({"MAPGEN_CACHE_DIR": "/c"}, Path("/c/jax")),
        ({"XDG_CACHE_HOME": "/x"}, Path("/x/mapgen/jax")),
    ],
)
def test_the_compilation_cache_directory_follows_the_environment(
    monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], expected: Path
) -> None:
    for name in ("MAPGEN_JAX_CACHE", "JAX_COMPILATION_CACHE_DIR", "MAPGEN_CACHE_DIR", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert jax_cache_dir() == expected


def _play(cache: Path) -> tuple[str, int]:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("JAX_COMPILATION_CACHE")}
    environment["MAPGEN_JAX_CACHE"] = str(cache)
    # Every program is cached, however quickly it compiles, so the small corridor loop is too.
    environment["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    environment["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
    done = subprocess.run(
        [sys.executable, "-c", _PLAY],
        env=environment,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    digest, hits = done.stdout.split()
    return digest, int(hits)


def test_a_play_loaded_from_the_compilation_cache_gives_the_same_bytes(tmp_path: Path) -> None:
    cache = tmp_path / "jax"
    first, first_hits = _play(cache)
    assert first_hits == 0
    assert any(cache.iterdir())
    second, second_hits = _play(cache)
    assert second_hits > 0
    assert first == second == PLAYED_SHA256


_SUMMARY = """
import jax, jax.numpy as jnp
from mapgen.sim import jaxcache
jaxcache.configure()
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jaxcache.count_cache_events()
jax.jit(lambda x: jnp.sin(x) * 3.0 + 1.0)(jnp.arange(7.0)).block_until_ready()
print(jaxcache.cache_summary())
"""


def test_the_summary_line_reports_misses_then_hits_for_the_same_program_run_twice(tmp_path: Path) -> None:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("JAX_COMPILATION_CACHE")}
    environment["MAPGEN_JAX_CACHE"] = str(tmp_path / "jax")
    lines = [
        subprocess.run(
            [sys.executable, "-c", _SUMMARY], env=environment, check=True, capture_output=True, text=True
        ).stdout.strip()
        for _ in range(2)
    ]
    first, second = (
        re.search(rf"{re.escape(str(tmp_path / 'jax'))}: (\d+) hits, (\d+) misses", line) for line in lines
    )
    assert first is not None
    assert second is not None
    assert (first[1], int(first[2]) > 0) == ("0", True)
    assert (int(second[1]) > 0, second[2]) == (True, "0")
