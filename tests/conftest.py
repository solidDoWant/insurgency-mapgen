"""Shared fixtures. Corpus tests take `corpus_dir` (or `corpus_maps`), which
skip them when the official corpus is absent: CI has no game files."""

import gc
import os
import sys
import tempfile
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
from hypothesis import settings

from mapgen.analyze.cache import cache_from_environment
from mapgen.corpus import CORPUS_ENV, default_corpus_dir
from mapgen.corpus.manifest import MANIFEST_NAME, read_manifest

# Many tests compile the same JAX program again. A shared on-disk cache makes each compile happen once for
# every test worker. The variables are read when JAX is first imported, so they are set here, before any test.
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path(tempfile.gettempdir()) / "mapgen-jax-test-cache"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")

# CPU load on a shared CI node must not fail a property test for being slow: no per-example deadline.
# The number of examples is unchanged.
settings.register_profile("mapgen", deadline=None)
settings.load_profile("mapgen")

# Tests marked `corpus` or `service` run only when this variable is exactly "1".
LIVE_ENV = "MAPGEN_LIVE_TESTS"
LIVE_MARKERS = ("corpus", "service", "real_run")
LIVE_SKIP_REASON = f"live test: set {LIVE_ENV}=1 to run it (see docs/dev/README.md)"

# Space-separated map names `make corpus-check MAPS=...` limits the run to.
MAPS_ENV = "MAPGEN_CORPUS_MAPS"


@pytest.fixture(autouse=True)
def keep_xla_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo any change a test (or a command it runs) makes to `XLA_FLAGS`, which changes JAX compile-cache keys."""
    if "XLA_FLAGS" in os.environ:
        monkeypatch.setenv("XLA_FLAGS", os.environ["XLA_FLAGS"])
    else:
        monkeypatch.delenv("XLA_FLAGS", raising=False)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip every `corpus` and `service` test unless MAPGEN_LIVE_TESTS=1, whatever `-m` selected.
    The scoreboard reads the reason to report such scenarios as `live: not run`."""
    if os.environ.get(LIVE_ENV) == "1":
        return
    skip = pytest.mark.skip(reason=LIVE_SKIP_REASON)
    for item in items:
        if any(item.get_closest_marker(name) for name in LIVE_MARKERS):
            item.add_marker(skip)


def _release_compiled_loops() -> None:
    if "mapgen.sim.jaxbatch" not in sys.modules:
        return
    import jax  # noqa: PLC0415

    from mapgen.sim.jaxbatch import clear_loop_cache  # noqa: PLC0415

    clear_loop_cache()
    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()


@pytest.fixture(autouse=True, scope="module")
def free_compiled_loops() -> Iterator[None]:
    """Drop the module's compiled JAX loops when it ends.

    Each cached loop keeps its first batch alive (the map, its ray matrix), so a pytest worker
    that runs many simulator modules would otherwise hold dozens of them at once. Later modules
    still reuse the compiles through JAX's on-disk cache.
    """
    yield
    _release_compiled_loops()


@pytest.fixture
def free_compiled_loops_each_test() -> Iterator[None]:
    """Drop the compiled JAX loops after every test of a module that opts in.

    For modules whose tests each compile their own loops: kept until the module ends, they
    pile up to more than the biggest single test needs.
    """
    yield
    _release_compiled_loops()


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    """The official corpus (read-only). Skips the test when it is missing."""
    corpus = default_corpus_dir()
    if not (corpus / MANIFEST_NAME).is_file():
        pytest.skip(f"no official corpus at {corpus} (set {CORPUS_ENV} to its directory)")
    return corpus


@pytest.fixture(scope="session")
def corpus_maps(corpus_dir: Path) -> list[str]:
    """The corpus maps to run on: those named in $MAPGEN_CORPUS_MAPS, else every map the manifest lists."""
    listed = sorted({item.map_name for item in read_manifest(corpus_dir)})
    wanted = os.environ.get(MAPS_ENV, "").split()
    unknown = sorted(set(wanted) - set(listed))
    if unknown:
        pytest.fail(f"{MAPS_ENV} names maps the corpus doesn't have: {', '.join(unknown)}")
    return [name for name in listed if not wanted or name in wanted]


@pytest.fixture(scope="session")
def corpus_documents(corpus_dir: Path, corpus_maps: list[str]) -> dict[str, dict[str, bytes]]:
    """Every analyzer's JSON bytes on each corpus map, by map then analyzer name.
    Computed once per session, maps in parallel, each analyzer once per map."""
    from tests.corpus.passes import analyze_all, run_per_map  # noqa: PLC0415

    return run_per_map(partial(analyze_all, cache=cache_from_environment(False)), corpus_dir, corpus_maps)


@pytest.fixture
def build_service() -> tuple[str, str]:
    """The URL and token of the deployed build service. Skips the test when it is not reachable."""
    from mapgen.build.remote import RemoteBuildError, service_from_environment, service_reachable  # noqa: PLC0415

    try:
        url, token = service_from_environment()
    except RemoteBuildError as error:
        pytest.skip(str(error))
    if not service_reachable(url):
        pytest.skip(f"the build service at {url} did not answer GET /healthz")
    return url, token


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Report the size of JAX's persistent compile cache, so a CI log shows that it was used."""
    directory = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not directory or not Path(directory).is_dir():
        return
    sizes = [f.stat().st_size for f in Path(directory).rglob("*") if f.is_file()]
    terminalreporter.write_line(f"jax compilation cache {directory}: {len(sizes)} files, {sum(sizes)} bytes")


FAILED_TESTS_FILE_ENV = "MAPGEN_FAILED_TESTS_FILE"
_failed_tests: dict[str, None] = {}


def _note_failure(report: pytest.TestReport | pytest.CollectReport) -> None:
    if report.failed:
        word = "FAILED" if getattr(report, "when", "call") == "call" else "ERROR"
        _failed_tests.setdefault(f"{word} {report.nodeid}")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    _note_failure(report)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    _note_failure(report)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Write the `FAILED`/`ERROR` node IDs to the file in MAPGEN_FAILED_TESTS_FILE (the CI stage wrapper
    prints it as the last lines of the log, which the check-run text keeps). With xdist only the controller writes."""
    path = os.environ.get(FAILED_TESTS_FILE_ENV)
    if not path or hasattr(session.config, "workerinput") or not _failed_tests:
        return
    Path(path).write_text("".join(f"{line}\n" for line in _failed_tests))
