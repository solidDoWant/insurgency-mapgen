"""Corpus analyzer runs shared by the corpus tests.

Each map runs every analyzer once, with one shared `documents` dict so an
analyzer that others use runs once, and maps run in parallel processes."""

import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from mapgen.analyze import Registry, registered, write


def analyze_all(corpus: Path, map_name: str, registry: Registry | None = None) -> dict[str, bytes]:
    """The JSON bytes of every analyzer on one map, each analyzer run once."""
    registry = registered() if registry is None else registry
    documents: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as out:
        for analyzer in registry:
            write(analyzer, corpus, map_name, Path(out), registry=registry, documents=documents)
    return documents


def differing(first: Mapping[str, bytes], second: Mapping[str, bytes]) -> list[str]:
    """Names of the analyzers whose bytes differ between two passes, sorted."""
    return sorted(name for name in first.keys() | second.keys() if first.get(name) != second.get(name))


def run_per_map[T](function: Callable[[Path, str], T], corpus: Path, maps: Sequence[str]) -> dict[str, T]:
    """`function(corpus, map)` for each map, in as many processes as the VM has CPUs.
    `function` must be defined at module level. Errors in a worker are raised here."""
    workers = max(1, min(len(maps), os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        return dict(zip(maps, pool.map(function, [corpus] * len(maps), maps), strict=True))
