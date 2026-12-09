"""Per-test JAX compile seconds and counts: the top list, the saved baseline and the budget check.

`tests/conftest.py` feeds each backend compile (or cache load) in from JAX's monitoring events. The seconds
are wall time, so they grow with the CPU load of the CI node and only feed the top list. The budget compares
the number of programs a test compiles for the first time (persistent cache misses). A cache load is not
counted: it depends on which tests ran earlier in the same worker, and a fast-lane run runs only a subset. The
count does not depend on the CPU load. The baseline is a JSON file in the JAX cache folder, so the golden
cache of the last good master run carries it to pull request runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

TOP_COUNT = 10


def merge_counts(into: dict[str, int], other: dict[str, int]) -> None:
    """Add the counts of `other` (one xdist worker) to `into`."""
    for test, count in other.items():
        into[test] = into.get(test, 0) + count


def merge_seconds(into: dict[str, float], other: dict[str, float]) -> None:
    """Add the seconds of `other` (one xdist worker) to `into`."""
    for test, seconds in other.items():
        into[test] = into.get(test, 0.0) + seconds


def top_lines(seconds: dict[str, float], count: int = TOP_COUNT) -> list[str]:
    """The `count` tests with the most compile seconds, most first; ties are in test-name order."""
    ranked = sorted(seconds.items(), key=lambda item: (-item[1], item[0]))[:count]
    return [f"  {value:7.1f} s  {test}" for test, value in ranked if value > 0]


def over_budget(counts: dict[str, int], baseline: dict[str, float], budget: float) -> list[str]:
    """One message per test that compiled more than `budget` programs more than in the baseline. A test missing
    from the baseline has nothing to compare with and passes. Exactly `budget` programs more is allowed."""
    found = []
    for test in sorted(counts):
        if test not in baseline:
            continue
        added = counts[test] - baseline[test]
        if added > budget:
            found.append(
                f"{test} added {added:g} compiled programs"
                f" ({baseline[test]:g} on master, {counts[test]} here); the limit is {budget:g}"
            )
    return found


def baseline_path(cache_dir: str, stage: str) -> Path:
    return Path(cache_dir) / "compile-misses" / f"{stage}.json"


def load_baseline(path: Path) -> dict[str, float]:
    """The saved seconds, or an empty dict when the file is missing or unreadable."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): float(v) for k, v in data.items() if isinstance(v, int | float)}


def save_baseline(path: Path, seconds: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps({k: round(v, 3) for k, v in sorted(seconds.items())}, indent=0, sort_keys=True))
    temporary.replace(path)


# State of this process: compile seconds per test (an xdist worker's own, then every worker's on the controller).
_seconds: dict[str, float] = {}
_counts: dict[str, int] = {}
_current_test = ""
_failures: list[str] = []


def record(duration_secs: float) -> None:
    """Add the seconds of a backend compile or cache load to the test that is running."""
    if _current_test:
        _seconds[_current_test] = _seconds.get(_current_test, 0.0) + duration_secs


def record_miss() -> None:
    """Count a program the persistent cache did not have, for the test that is running."""
    if _current_test:
        _counts[_current_test] = _counts.get(_current_test, 0) + 1


def pytest_runtest_setup(item: pytest.Item) -> None:
    global _current_test  # noqa: PLW0603
    _current_test = item.nodeid


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object) -> None:
    output = getattr(node, "workeroutput", {})
    merge_seconds(_seconds, output.get("test_compile_seconds", {}))
    merge_counts(_counts, output.get("test_compile_counts", {}))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """A worker hands its seconds to the controller. The controller compares them with the baseline saved by
    the last master run (MAPGEN_COMPILE_BUDGET_PROGRAMS turns the check on), then saves them as the new one."""
    if hasattr(session.config, "workeroutput"):
        session.config.workeroutput["test_compile_seconds"] = dict(_seconds)
        session.config.workeroutput["test_compile_counts"] = dict(_counts)
        return
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    stage = os.environ.get("MAPGEN_STAGE_LABEL")
    if not cache_dir or not stage or not _seconds:
        return
    path = baseline_path(cache_dir, stage)
    budget = os.environ.get("MAPGEN_COMPILE_BUDGET_PROGRAMS")
    if budget:
        baseline = load_baseline(path)
        if baseline:
            _failures.extend(over_budget(_counts, baseline, float(budget)))
    save_baseline(path, {test: float(count) for test, count in _counts.items()})
    if _failures and exitstatus == 0:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if _seconds:
        terminalreporter.write_line(f"jax compile seconds of the {TOP_COUNT} slowest tests:")
        for line in top_lines(_seconds):
            terminalreporter.write_line(line)
    for message in _failures:
        terminalreporter.write_line(f"JAX COMPILE BUDGET EXCEEDED: {message}", red=True)
