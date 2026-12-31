"""Shared fixtures. Corpus tests take `corpus_dir` (or `corpus_maps`), which
skip them when the official corpus is absent: CI has no game files."""

import contextlib
import ctypes
import gc
import logging
import os
import sys
import tempfile
import warnings
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
from _pytest.nodeid import NodeId
from hypothesis import settings

from mapgen.analyze.cache import cache_from_environment
from mapgen.corpus import CORPUS_ENV, default_corpus_dir
from mapgen.corpus.manifest import MANIFEST_NAME, read_manifest
from mapgen.corpus.roles import STOCK_MAPS
from tests import compile_budget

pytest_plugins = ["tests.crash_recovery", "tests.worker_exit"]

# The warm check of a trainer test plays in the test process unless the test names workers: the default would take
# every free core of the host.
os.environ.setdefault("MAPGEN_WARM_WORKERS", "1")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    """Make `xdist_group` work: pytest reads a test's id from `_id`, but pytest-xdist writes the
    group name into `_nodeid`, so without this every group is ignored and its tests spread over the workers.
    """
    for item in session.items:
        grouped = getattr(item, "_nodeid", None)
        if isinstance(grouped, str) and grouped != item.nodeid:
            item._id = NodeId.parse(grouped)
    # Every worker collects the same tests: one of them writes the list.
    path = os.environ.get(TEST_PLAN_FILE_ENV)
    if path and os.environ.get("PYTEST_XDIST_WORKER", "gw0") == "gw0":
        # Appended: a stage can run a pytest process for each of its files (scripts/ci/pytest-each-file.sh).
        with Path(path).open("a") as handle:
            handle.write("".join(f"{item.nodeid}\n" for item in session.items))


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

# Opt-in eager mode (`MAPGEN_TEST_EAGER=1`): tests under tests/sim/ (unless marked `jit` or `slow_bench`)
# run inside `jax.disable_jit()`. Defaults to `"0"` because shared-process warm JIT avoids AOT errors and
# ran faster in local benchmarks.
EAGER_ENV = "MAPGEN_TEST_EAGER"
FREE_EACH_TEST_ENV = "MAPGEN_FREE_EACH_TEST"
SLOW_BENCH_FILE = Path(__file__).resolve().parent / "ci" / "slow_bench_files.txt"
JIT_SMOKE_FILE = Path(__file__).resolve().parent / "ci" / "jit_smoke_files.txt"
_REPO_ROOT = Path(__file__).resolve().parent.parent


def eager_mode_enabled() -> bool:
    """Whether eager execution (`jax.disable_jit()`) is enabled for eligible simulator tests."""
    return os.environ.get(EAGER_ENV, "0") == "1"


def _load_listed_files(path: Path) -> frozenset[str]:
    """Read repo-relative test file paths from a comment-annotated list file."""
    if not path.is_file():
        return frozenset()
    return frozenset(line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()) - {""}


def load_slow_bench_files(path: Path = SLOW_BENCH_FILE) -> frozenset[str]:
    """Read repo-relative test file paths listed in `tests/ci/slow_bench_files.txt`."""
    return _load_listed_files(path)


def load_jit_smoke_files(path: Path = JIT_SMOKE_FILE) -> frozenset[str]:
    """Read repo-relative test file paths listed in `tests/ci/jit_smoke_files.txt`."""
    return _load_listed_files(path)


def _item_repo_path(item: pytest.Item) -> str | None:
    try:
        return Path(item.path).resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return None


@pytest.fixture(autouse=True)
def eager_sim_tests(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run simulator rule tests eagerly (`jax.disable_jit()`) unless disabled or marked `jit`/`slow_bench`.

    Only enters `jax.disable_jit()` when `jax` is already imported so non-JAX unit tests never import JAX.
    """
    if not eager_mode_enabled():
        yield
        return
    if request.node.get_closest_marker("jit") or request.node.get_closest_marker("slow_bench"):
        yield
        return
    try:
        rel = Path(request.path).resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        yield
        return
    if not rel.startswith("tests/sim/"):
        yield
        return
    jax = sys.modules.get("jax")
    if jax is None:
        yield
        return
    with jax.disable_jit():
        yield


@pytest.fixture(autouse=True)
def keep_xla_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo any change a test (or a command it runs) makes to `XLA_FLAGS`, which changes JAX compile-cache keys."""
    if "XLA_FLAGS" in os.environ:
        monkeypatch.setenv("XLA_FLAGS", os.environ["XLA_FLAGS"])
    else:
        monkeypatch.delenv("XLA_FLAGS", raising=False)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Auto-apply `slow_bench` and `jit` markers from their central lists in `tests/ci/`, and skip every
    `corpus` and `service` test unless MAPGEN_LIVE_TESTS=1, whatever `-m` selected.
    The scoreboard reads the reason to report such scenarios as `live: not run`."""
    slow_files = load_slow_bench_files()
    jit_files = load_jit_smoke_files()
    if slow_files or jit_files:
        slow_mark = pytest.mark.slow_bench
        jit_mark = pytest.mark.jit
        for item in items:
            rel = _item_repo_path(item)
            if rel in slow_files and item.get_closest_marker("slow_bench") is None:
                item.add_marker(slow_mark)
            if rel in jit_files and item.get_closest_marker("jit") is None:
                item.add_marker(jit_mark)
    if os.environ.get(LIVE_ENV) == "1":
        return
    skip = pytest.mark.skip(reason=LIVE_SKIP_REASON)
    for item in items:
        if any(item.get_closest_marker(name) for name in LIVE_MARKERS):
            item.add_marker(skip)


def trim_heap() -> None:
    """Hand freed memory back to the system.

    Freed compiler memory stays in the process's malloc arenas until it is trimmed: a worker that ran a
    heavy module kept about 1.5 GiB more than it used.
    """
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def release_compiled_loops() -> None:
    """Drop what this process compiled so far, and give the memory back."""
    # Read from sys.modules, not imported: an import here would make every test file depend on the
    # simulator sources in the result cache, which follows imports.
    jax = sys.modules.get("jax")
    if jax is None:
        return
    jaxbatch = sys.modules.get("mapgen.sim.jaxbatch")
    if jaxbatch is not None:
        jaxbatch.clear_loop_cache()
    jax.clear_caches()
    gc.collect()
    trim_heap()


@pytest.fixture(autouse=True, scope="module")
def free_compiled_loops() -> Iterator[None]:
    """Drop the module's compiled JAX loops when it ends, if JAX actually compiled anything.

    Each cached loop keeps its first batch alive (the map, its ray matrix), so a pytest worker
    that runs many simulator modules would otherwise hold dozens of them at once. Later modules
    still reuse the compiles through JAX's on-disk cache.
    """
    yield
    if eager_mode_enabled() and not _jax_compiles["compiles"]:
        return
    release_compiled_loops()


# A test process over this many MiB of resident memory after a test drops its compiled loops at once, not at the end
# of the module. Modules of many tests that each compile their own loops (parametrized policies, stages, maps) grew a
# CI stage's single test process from 0.6 GiB to over 4 GiB before the module ended. 0 turns it off.
RELEASE_ENV = "MAPGEN_TEST_RELEASE_OVER_MIB"
DEFAULT_RELEASE_OVER_MIB = 2048

_log = logging.getLogger(__name__)


def release_limit(value: str | None) -> int:
    """The release limit in MiB from the value of `RELEASE_ENV`: the default when unset or not a whole number."""
    if value is None or not value.strip():
        return DEFAULT_RELEASE_OVER_MIB
    try:
        return int(value)
    except ValueError:
        warnings.warn(
            f"{RELEASE_ENV}={value!r} is not a whole number of MiB; using {DEFAULT_RELEASE_OVER_MIB}", stacklevel=1
        )
        return DEFAULT_RELEASE_OVER_MIB


RELEASE_OVER_MIB = release_limit(os.environ.get(RELEASE_ENV))

# False after a release that left the process still over the limit: its memory is then not the compiled loops, and
# releasing again after every later test would only cost each one a reload. True again once it drops under the limit.
_release_armed = {"armed": True}


def _resident_mib() -> int:
    """The resident memory of this process in MiB, or 0 where /proc is missing."""
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
    except OSError:
        return 0
    return pages * os.sysconf("SC_PAGE_SIZE") // (1 << 20)


def release_if_over_limit() -> bool:
    """Drop the compiled JAX loops when the process is over `RELEASE_OVER_MIB`, also after it handed its freed memory
    back; True when it released.

    After a release that leaves the process over the limit, the next release waits until it has been under it once.
    """
    limit = RELEASE_OVER_MIB
    if limit <= 0:
        return False
    before = _resident_mib()
    if before > limit and _release_armed["armed"]:
        # Most of it can be freed memory that the process has not handed back. The programs stay when that is enough, so
        # the next test finds them.
        gc.collect()
        trim_heap()
        before = _resident_mib()
    if before <= limit:
        _release_armed["armed"] = True
        return False
    if not _release_armed["armed"]:
        return False
    release_compiled_loops()
    after = _resident_mib()
    _release_armed["armed"] = after <= limit
    _log.warning("released compiled JAX loops: %d MiB -> %d MiB (limit %d MiB)", before, after, limit)
    return True


@pytest.fixture(autouse=True)
def free_compiled_loops_over_budget() -> Iterator[None]:
    """Drop the compiled JAX loops after a test that leaves the process over `RELEASE_OVER_MIB`.

    The next test of the module then loads its compiles from JAX's on-disk cache and traces them again (about 10 s
    for each release in a simulator module); a module that stays under the limit keeps its loops until it ends.
    """
    yield
    release_if_over_limit()


@pytest.fixture
def free_compiled_loops_each_test() -> Iterator[None]:
    """Drop the compiled JAX loops after every test of a module that opts in.

    No-op by default so shared-process JIT runs keep their warm compiled loops in memory.
    Set `MAPGEN_FREE_EACH_TEST=1` to re-enable per-test cache clearing on memory-constrained hosts.
    """
    yield
    if os.environ.get(FREE_EACH_TEST_ENV) != "1":
        return
    release_compiled_loops()


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    """The official corpus (read-only). Skips the test when it is missing."""
    corpus = default_corpus_dir()
    if not (corpus / MANIFEST_NAME).is_file():
        pytest.skip(f"no official corpus at {corpus} (set {CORPUS_ENV} to its directory)")
    return corpus


def select_corpus_maps(corpus: Path, wanted: list[str]) -> list[str]:
    """The corpus maps to run on: those in `wanted` (stock or workshop), else the stock maps the manifest lists.
    The workshop maps are a training-only role; their numbers are not the stock maps' facts."""
    listed = sorted({item.map_name for item in read_manifest(corpus)})
    unknown = sorted(set(wanted) - set(listed))
    if unknown:
        pytest.fail(f"{MAPS_ENV} names maps the corpus doesn't have: {', '.join(unknown)}")
    return [name for name in listed if (name in wanted if wanted else name in STOCK_MAPS)]


@pytest.fixture(scope="session")
def corpus_maps(corpus_dir: Path) -> list[str]:
    """The corpus maps to run on: those named in $MAPGEN_CORPUS_MAPS, else the stock maps (`select_corpus_maps`)."""
    return select_corpus_maps(corpus_dir, os.environ.get(MAPS_ENV, "").split())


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


def pytest_configure(config: pytest.Config) -> None:
    # The hook belongs to xdist, which may be off. Marked here so that compile_budget needs no pytest to import.
    pytest.hookimpl(optionalhook=True)(compile_budget.pytest_testnodedown)
    config.pluginmanager.register(compile_budget, "mapgen-compile-budget")


# The size (bytes) that a run leaves JAX's compile cache at, at most: all stages of a CI run share one folder, and each
# prunes it when it ends.
JAX_CACHE_LIMIT_ENV = "MAPGEN_JAX_CACHE_LIMIT_BYTES"


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Report each test file's total time, then the size of JAX's persistent compile cache, so a CI log shows
    that it was used."""
    if _file_seconds:
        terminalreporter.write_sep("=", "test file times (setup + call + teardown)")
        for line in file_time_lines(_file_seconds):
            terminalreporter.write_line(line)
    directory = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not directory or not Path(directory).is_dir():
        return
    limit = os.environ.get(JAX_CACHE_LIMIT_ENV)
    if limit and "PYTEST_XDIST_WORKER" not in os.environ:
        from mapgen.sim import jaxcache  # noqa: PLC0415 - imports JAX, which a run without a limit may not need

        dropped = jaxcache.prune(Path(directory), int(limit))
        terminalreporter.write_line(f"jax compilation cache: dropped {dropped} programs over its limit")
    terminalreporter.write_line(jax_cache_summary(Path(directory), limit))
    if any(_jax_compiles.values()):
        terminalreporter.write_line(jax_compile_summary(_jax_compiles))
    jaxcache_mod = sys.modules.get("mapgen.sim.jaxcache")
    if jaxcache_mod is not None:
        s3_line = jaxcache_mod.s3_cache_summary()
        if s3_line is not None:
            terminalreporter.write_line(s3_line)


# JAX's compile counts in this process, summed with every xdist worker's on the controller. A stage whose
# cache entries were evicted shows it here as misses and compile seconds, not only as a slower stage.
_jax_compiles: dict[str, float] = {"hits": 0, "misses": 0, "compiles": 0, "compile_seconds": 0.0}
_JAX_EVENTS = {"/jax/compilation_cache/cache_hits": "hits", "/jax/compilation_cache/cache_misses": "misses"}
_JAX_MISS_EVENT = "/jax/compilation_cache/cache_misses"
_JAX_HIT_EVENT = "/jax/compilation_cache/cache_hits"
_JAX_COMPILE_DURATION = "/jax/core/compile/backend_compile_duration"
_jax_listening = False


def _on_jax_event(event: str, **_: object) -> None:
    name = _JAX_EVENTS.get(event)
    if name:
        _jax_compiles[name] += 1
    if event == _JAX_MISS_EVENT:
        compile_budget.record_miss()
    elif event == _JAX_HIT_EVENT:
        compile_budget.record_hit()


def _on_jax_duration(event: str, duration_secs: float, **_: str | int) -> None:
    if event == _JAX_COMPILE_DURATION:
        _jax_compiles["compiles"] += 1
        _jax_compiles["compile_seconds"] += duration_secs
        compile_budget.record(duration_secs)


def jax_cache_summary(directory: Path, limit: str | None) -> str:
    """One line: the programs in the cache folder, their size and the limit on it. Only the program files count,
    as in `jaxcache.prune`."""
    sizes = []
    for program in directory.glob("*-cache"):
        with contextlib.suppress(FileNotFoundError):  # another process that shares the folder can drop it meanwhile
            sizes.append(program.stat().st_size)
    shown = f"limit {limit} bytes" if limit else "no limit"
    return f"jax compilation cache {directory}: {len(sizes)} programs, {sum(sizes)} bytes ({shown})"


def jax_compile_summary(counts: dict[str, float]) -> str:
    """One line: the persistent cache's hits and misses, and the backend compile steps (an XLA compile, or a
    program loaded from the cache) and their seconds."""
    return (
        f"jax compiles: {int(counts['hits'])} cache hits, {int(counts['misses'])} cache misses,"
        f" {int(counts['compiles'])} backend compiles or cache loads taking {counts['compile_seconds']:.1f} s"
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Count JAX's compiles once a test module has imported JAX; a run without JAX never imports it.

    Also records the test being started for the stage's memory budget check (scripts/ci/stage-memory.sh).
    """
    global _jax_listening  # noqa: PLW0603
    current = os.environ.get("MAPGEN_CURRENT_TEST_FILE")
    if current:
        Path(current).write_text(item.nodeid + "\n", encoding="utf-8")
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


FAILED_TESTS_FILE_ENV = "MAPGEN_FAILED_TESTS_FILE"
TEST_TIMES_FILE_ENV = "MAPGEN_TEST_TIMES_FILE"
# The file that gets the id of every test this run is to play and "done <id>" for each one that finished, so that a
# stage that is stopped can name the tests that did not run (scripts/ci/stage-not-run.sh).
TEST_PLAN_FILE_ENV = "MAPGEN_TEST_PLAN_FILE"


# Seconds per test file (setup, call and teardown summed). The controller sees every worker's reports, so the
# terminal summary can show how a stage's time splits across files.
_file_seconds: dict[str, float] = {}


def file_time_lines(seconds: dict[str, float]) -> list[str]:
    """One line per test file, slowest first; equal times sort by path so the order is stable."""
    ranked = sorted(seconds.items(), key=lambda item: (-item[1], item[0]))
    return [f"{value:8.2f}s {path}" for path, value in ranked]


_failed_tests: dict[str, None] = {}


_state = {"controller": True}


def pytest_sessionstart(session: pytest.Session) -> None:
    """Only the controller writes the failed-tests file; an xdist worker has `workerinput`.
    The worker environment variable is no use: a test that starts its own pytest inherits it."""
    _state["controller"] = not hasattr(session.config, "workerinput")


def _note_failure(report: pytest.TestReport | pytest.CollectReport) -> None:
    """Record a failure and append its line to MAPGEN_FAILED_TESTS_FILE at once (the CI stage wrapper prints
    the file as the last lines of the log, which the check-run text keeps). Writing now, not at session
    finish, keeps the names when a hang guard interrupts xdist's own teardown."""
    if report.failed:
        word = "FAILED" if getattr(report, "when", "call") == "call" else "ERROR"
        line = f"{word} {report.nodeid}"
        path = os.environ.get(FAILED_TESTS_FILE_ENV)
        if line not in _failed_tests and path and _state["controller"]:
            with Path(path).open("a") as handle:
                handle.write(f"{line}\n")
        _failed_tests.setdefault(line)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    path = report.nodeid.split("::", 1)[0]
    _file_seconds[path] = _file_seconds.get(path, 0.0) + report.duration
    times_path = os.environ.get(TEST_TIMES_FILE_ENV)
    if times_path and _state["controller"]:
        # One line per report, written now: a hang guard ends the session before the terminal summary, and
        # scripts/ci/stage-times.sh prints these lines then.
        with Path(times_path).open("a") as handle:
            handle.write(f"{report.duration:.3f} {report.nodeid}\n")
    plan_path = os.environ.get(TEST_PLAN_FILE_ENV)
    # A test that the guard interrupts can still report its teardown, so only the report of its body counts. A test that
    # is skipped or fails before its body has no such report.
    if plan_path and _state["controller"] and (report.when == "call" or not report.passed):
        with Path(plan_path).open("a") as handle:
            handle.write(f"done {report.nodeid}\n")
    _note_failure(report)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    _note_failure(report)


EXIT_STATUS_FILE_ENV = "MAPGEN_PYTEST_EXIT_FILE"


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Hand an xdist worker's JAX compile counts to the controller. The controller writes its exit status to
    MAPGEN_PYTEST_EXIT_FILE: 1 means every test ran and some failed, so scripts/ci/cached-tests.sh can still save the
    files that passed (an interrupted or killed session writes another status, or none)."""
    if hasattr(session.config, "workeroutput"):
        session.config.workeroutput["jax_compiles"] = dict(_jax_compiles)
        return
    path = os.environ.get(EXIT_STATUS_FILE_ENV)
    if path and _state["controller"]:
        Path(path).write_text(f"{int(exitstatus)}\n")


@pytest.fixture(autouse=True)
def _no_setup_timings_between_tests() -> None:
    """The setup records are process-wide; a test starts without those of earlier tests."""
    from mapgen.sim import setuptiming  # noqa: PLC0415 - heavy import tree only when a test runs

    setuptiming.drain()
