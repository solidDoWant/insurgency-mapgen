"""Corpus analyzer runs shared by the corpus tests.

Each map runs every analyzer once, with one shared `documents` dict so an
analyzer that others use runs once, and maps run in parallel processes."""

import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from mapgen.analyze import Registry, code_key, registered, write
from mapgen.analyze.cache import default_cache_dir
from mapgen.workerpool import kill_workers_on_failure

FULL_PASS_ENV = "MAPGEN_FULL_DETERMINISM"
RECORD_FILE = "determinism.json"


def analyze_all(
    corpus: Path, map_name: str, registry: Registry | None = None, cache: Path | None = None
) -> dict[str, bytes]:
    """The JSON bytes of every analyzer on one map, each analyzer run once
    (or read from `cache` when its key is stored there)."""
    registry = registry or registered()
    documents: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as out:
        for analyzer in registry:
            write(analyzer, corpus, map_name, Path(out), registry=registry, documents=documents, cache=cache)
    return documents


def analyze_from_scratch(corpus: Path, map_name: str, names: Sequence[str]) -> dict[str, bytes]:
    """The JSON bytes of the named analyzers on one map, run with no cache."""
    registry = registered()
    documents: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as out:
        for name in names:
            write(registry[name], corpus, map_name, Path(out), registry=registry, documents=documents)
    return {name: documents[name] for name in names}


def current_code_keys(registry: Registry | None = None) -> dict[str, str]:
    """The code key of every analyzer."""
    registry = registry or registered()
    return {analyzer.name: code_key(analyzer, registry) for analyzer in registry}


def record_path() -> Path:
    return default_cache_dir() / RECORD_FILE


def stale_analyzers(recorded: Mapping[str, str], current: Mapping[str, str], *, full: bool = False) -> list[str]:
    """The analyzers to run from scratch: those whose code key differs from the
    last passing pass (or all of them when `full`), sorted."""
    return sorted(name for name, key in current.items() if full or recorded.get(name) != key)


def read_record(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(name): str(key) for name, key in data.items()} if isinstance(data, dict) else {}


def write_record(path: Path, keys: Mapping[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(keys.items())), indent=2) + "\n", encoding="utf-8")


def differing(first: Mapping[str, bytes], second: Mapping[str, bytes]) -> list[str]:
    """Names of the analyzers whose bytes differ between two passes, sorted."""
    return sorted(name for name in first.keys() | second.keys() if first.get(name) != second.get(name))


def run_per_map[T](function: Callable[[Path, str], T], corpus: Path, maps: Sequence[str]) -> dict[str, T]:
    """`function(corpus, map)` for each map, in as many processes as the VM has CPUs.
    `function` must be defined at module level. Errors in a worker are raised here."""
    workers = max(1, min(len(maps), os.cpu_count() or 1))
    with kill_workers_on_failure(ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))) as pool:
        return dict(zip(maps, pool.map(function, [corpus] * len(maps), maps), strict=True))
