"""Which unit tests a pull request needs: the ones that import a changed file, directly or not.

Usage: python3 -m tests.ci.select_tests [BASE]

Prints one test file per line. A change to the CI config (`ci.yaml`, `Makefile`, `.tekton/`, the
dependency files) selects no test by itself: `tests/ci` checks its consistency and `master` runs the
rest. A data file selects the tests whose source names it, and the tests that import the Python files
that sit beside it. The tests of the split stages (`sim`, `solve`, ...) are never listed: those stages
run only on master. The tests in tests/ci always run.
"""

import fnmatch
import functools
import re
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

from tests.ci import stage_closure as sc

ALWAYS = ("tests/ci",)
# Each worker imports JAX and holds a few hundred MiB; four fit the 4 GiB pull request pod beside the other stages.
MAX_WORKERS = 4
# Mirrors `not-code` in ci.yaml.
NOT_CODE = ("*.md", "docs/**", ".claude/**", "LICENSE", ".github/renovate.json5", ".github/renovate/**", "spikes/**")
# Changes to these alter how CI runs, not what a test imports; `master` validates them.
CONFIG_FILES = set(sc.ENVIRONMENT_FILES)


def _not_code(file: str) -> bool:
    return any(fnmatch.fnmatch(file, pattern) for pattern in NOT_CODE)


def _split_tests() -> list[str]:
    """The tests that have their own CI stage (SIM_TESTS, SOLVE_TESTS and SMOKE_TESTS in the Makefile)."""
    return [t for v in ("SIM_TESTS", "SOLVE_TESTS", "SMOKE_TESTS") for t in sc.makefile_tests(v)]


def has_own_stage(file: str) -> bool:
    """Whether a test file runs in a split stage rather than in `unit`."""
    if file in sc.makefile_tests("UNIT_TESTS_IN_SPLIT_DIRS"):
        return False
    return any(file == s or file.startswith(f"{s}/") for s in _split_tests())


def _graph_files() -> list[Path]:
    roots = [sc.ROOT / "tests", sc.ROOT / "src", *sorted((sc.ROOT / "packages").glob("*/src"))]
    return sorted(p for root in roots for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _is_test(file: str) -> bool:
    return bool(re.search(r"(^|/)(test_[^/]*|[^/]*_test)\.py$", file)) and file.startswith("tests/")


def _sources() -> dict[str, str]:
    return {str(p.relative_to(sc.ROOT)): p.read_text() for p in _graph_files()}


def _referencing(file: str, sources: dict[str, str]) -> set[str]:
    """The Python files that stand for a changed data or deleted file.

    The test files whose text names it (a data file by its name, a deleted module by its stem, a fixture
    by its folder); failing that, any file that names it; failing that, a data file stands for the Python
    files in the directory that holds it.
    """
    path = Path(file)
    name = path.stem if path.suffix == ".py" else path.name
    holder = path.parts[2] if path.parts[:2] == ("tests", "fixtures") and len(path.parts) > 3 else ""

    def naming(candidates: dict[str, str]) -> set[str]:
        return {
            f
            for f, text in candidates.items()
            if name in text or (holder and re.search(rf"[\"']{re.escape(holder)}[\"']", text))
        }

    # A test that names the file reads it; failing that, a module that names it, and the tests behind that.
    found = naming({f: t for f, t in sources.items() if _is_test(f)}) or naming(sources)
    if found or path.suffix == ".py":
        return found
    return {f for f in sources if Path(f).parent == path.parent}


@functools.cache
def _dependents() -> dict[str, set[str]]:
    dependents: dict[str, set[str]] = defaultdict(set)
    for path in _graph_files():
        name = str(path.relative_to(sc.ROOT))
        for dependency in sc.dependencies(path):
            dependents[str(dependency.relative_to(sc.ROOT))].add(name)
    return dependents


def affected(changed: list[str]) -> list[str]:
    """The unit test files to run for the changed files."""
    sources: dict[str, str] | None = None
    relevant: set[str] = set()
    for file in changed:
        if file in CONFIG_FILES or file.startswith(f"{sc.CONFIG_DIR}/") or _not_code(file):
            continue
        if file.endswith(".py") and (sc.ROOT / file).exists():
            relevant.add(file)
            continue
        sources = sources if sources is not None else _sources()
        relevant |= _referencing(file, sources)
    dependents = _dependents()
    reached = set(relevant)
    todo = deque(relevant)
    while todo:
        for dependent in dependents[todo.popleft()]:
            if dependent not in reached:
                reached.add(dependent)
                todo.append(dependent)
    tests = {f for f in reached if _is_test(f) and not has_own_stage(f)}
    return sorted({*tests, *ALWAYS})


def count_tests(files: list[str]) -> int:
    """How many test functions the files define (a directory counts its test files); parametrized cases count once."""
    total = 0
    for entry in files:
        target = sc.ROOT / entry
        for path in sorted(target.rglob("*.py")) if target.is_dir() else [target]:
            if _is_test(str(path.relative_to(sc.ROOT))):
                total += len(re.findall(r"^\s*(?:async )?def test_", path.read_text(), re.MULTILINE))
    return total


def workers(test_count: int, limit: int = MAX_WORKERS) -> int:
    """pytest-xdist workers for a selection: one per 100 tests, from 1 to `limit` (at most MAX_WORKERS)."""
    return max(1, min(MAX_WORKERS, limit, -(-test_count // 100)))


def changed_files(base: str) -> list[str]:
    merge_base = subprocess.run(
        ["git", "merge-base", base, "HEAD"], cwd=sc.ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    out = subprocess.run(
        ["git", "diff", "--name-only", merge_base, "HEAD"], cwd=sc.ROOT, check=True, capture_output=True, text=True
    ).stdout
    return sorted(out.split())


if __name__ == "__main__":
    args = sys.argv[1:]
    selected = affected(changed_files(next((a for a in args if not a.startswith("--")), "origin/master")))
    if "--workers" in args:
        print(workers(count_tests(selected)))
    else:
        print("\n".join(selected))
