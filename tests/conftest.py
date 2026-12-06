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
from tests import compile_budget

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
    if any(_jax_compiles.values()):
        terminalreporter.write_line(jax_compile_summary(_jax_compiles))
    if _test_compile_seconds:
        terminalreporter.write_line(f"jax compile seconds of the {compile_budget.TOP_COUNT} slowest tests:")
        for line in compile_budget.top_lines(_test_compile_seconds):
            terminalreporter.write_line(line)
    for message in _budget_failures:
        terminalreporter.write_line(f"JAX COMPILE BUDGET EXCEEDED: {message}", red=True)


# JAX's compile counts in this process, summed with every xdist worker's on the controller. A stage whose
# cache entries were evicted shows it here as misses and compile seconds, not only as a slower stage.
_jax_compiles: dict[str, float] = {"hits": 0, "misses": 0, "compiles": 0, "compile_seconds": 0.0}
_JAX_EVENTS = {"/jax/compilation_cache/cache_hits": "hits", "/jax/compilation_cache/cache_misses": "misses"}
_JAX_COMPILE_DURATION = "/jax/core/compile/backend_compile_duration"
_jax_listening = False
# Compile seconds per test (a worker's own, then every worker's on the controller), and the test running now.
_test_compile_seconds: dict[str, float] = {}
_current_test = ""
_budget_failures: list[str] = []


def _on_jax_event(event: str, **_: object) -> None:
    name = _JAX_EVENTS.get(event)
    if name:
        _jax_compiles[name] += 1


def _on_jax_duration(event: str, duration_secs: float, **_: str | int) -> None:
    if event == _JAX_COMPILE_DURATION:
        _jax_compiles["compiles"] += 1
        _jax_compiles["compile_seconds"] += duration_secs
        if _current_test:
            _test_compile_seconds[_current_test] = _test_compile_seconds.get(_current_test, 0.0) + duration_secs


def jax_compile_summary(counts: dict[str, float]) -> str:
    """One line: the persistent cache's hits and misses, and the backend compile steps (an XLA compile, or a
    program loaded from the cache) and their seconds."""
    return (
        f"jax compiles: {int(counts['hits'])} cache hits, {int(counts['misses'])} cache misses,"
        f" {int(counts['compiles'])} backend compiles or cache loads taking {counts['compile_seconds']:.1f} s"
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Count JAX's compiles once a test module has imported JAX; a run without JAX never imports it."""
    global _jax_listening, _current_test  # noqa: PLW0603
    _current_test = item.nodeid
    if _jax_listening or "jax" not in sys.modules:
        return
    _jax_listening = True
    from jax import monitoring  # noqa: PLC0415

    monitoring.register_event_listener(_on_jax_event)
    monitoring.register_event_duration_secs_listener(_on_jax_duration)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object) -> None:
    """Add an xdist worker's JAX compile counts to the controller's."""
    counts = getattr(node, "workeroutput", {}).get("jax_compiles", {})
    for name, value in counts.items():
        _jax_compiles[name] += value
    compile_budget.merge_seconds(
        _test_compile_seconds, getattr(node, "workeroutput", {}).get("test_compile_seconds", {})
    )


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


def _check_compile_budget() -> None:
    """On the controller: compare the per-test compile seconds with the baseline saved by the last master run
    (MAPGEN_COMPILE_BUDGET_SECONDS turns the check on), then save them as the new baseline."""
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    stage = os.environ.get("MAPGEN_STAGE_LABEL")
    if not cache_dir or not stage or not _test_compile_seconds:
        return
    path = compile_budget.baseline_path(cache_dir, stage)
    budget = os.environ.get("MAPGEN_COMPILE_BUDGET_SECONDS")
    if budget:
        baseline = compile_budget.load_baseline(path)
        if baseline:
            _budget_failures.extend(compile_budget.over_budget(_test_compile_seconds, baseline, float(budget)))
    compile_budget.save_baseline(path, _test_compile_seconds)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Hand an xdist worker's JAX compile counts to the controller. Write the `FAILED`/`ERROR` node IDs to the
    file in MAPGEN_FAILED_TESTS_FILE (the CI stage wrapper prints it as the last lines of the log, which the
    check-run text keeps). With xdist only the controller writes."""
    if hasattr(session.config, "workeroutput"):
        session.config.workeroutput["jax_compiles"] = dict(_jax_compiles)
        session.config.workeroutput["test_compile_seconds"] = dict(_test_compile_seconds)
    else:
        _check_compile_budget()
        if _budget_failures and exitstatus == 0:
            session.exitstatus = 1
    path = os.environ.get(FAILED_TESTS_FILE_ENV)
    if not path or hasattr(session.config, "workerinput") or not _failed_tests:
        return
    Path(path).write_text("".join(f"{line}\n" for line in _failed_tests))
