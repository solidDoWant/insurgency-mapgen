"""Which unit tests a pull request needs: the ones that import a changed file, directly or not.

Usage: python3 -m tests.ci.select_tests [BASE]

Prints one test file per line, or the single word `all` when the change can alter what any test
does (the environment, a data file, a deleted file). The tests of the `sim` and `solve` stages are
never listed: those stages run only on master, or on a pull request with the `ci:full` label.
The stage-paths guard in tests/ci always runs.
"""

import fnmatch
import re
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

from tests.ci import stage_closure as sc

ALWAYS = ("tests/ci",)
# Mirrors `not-code` in ci.yaml.
NOT_CODE = ("*.md", "docs/**", ".claude/**", "LICENSE", ".github/renovate.json5", ".github/renovate/**", "spikes/**")
SOURCE_ROOTS = ("src/", "packages/", "tests/")
# Changes to these can alter every test.
EVERYTHING = {*sc.ENVIRONMENT_FILES, "tests/conftest.py"}


def _not_code(file: str) -> bool:
    return any(fnmatch.fnmatch(file, pattern) for pattern in NOT_CODE)


def _split_tests() -> list[str]:
    """The tests that have their own CI stage (SIM_TESTS and SOLVE_TESTS in the Makefile)."""
    return [*sc.makefile_tests("SIM_TESTS"), *sc.makefile_tests("SOLVE_TESTS")]


def _graph_files() -> list[Path]:
    roots = [sc.ROOT / "tests", sc.ROOT / "src", *sorted((sc.ROOT / "packages").glob("*/src"))]
    return sorted(p for root in roots for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def affected(changed: list[str]) -> list[str] | None:
    """The unit test files to run for the changed files; None when all of them must run."""
    relevant = []
    for file in changed:
        if file in EVERYTHING or file.startswith(f"{sc.CONFIG_DIR}/") or not (sc.ROOT / file).exists():
            return None
        if _not_code(file):
            continue
        if not file.endswith(".py"):
            if file.startswith(SOURCE_ROOTS):
                return None
            continue
        relevant.append(file)
    dependents: dict[str, set[str]] = defaultdict(set)
    for path in _graph_files():
        name = str(path.relative_to(sc.ROOT))
        for dependency in sc.dependencies(path):
            dependents[str(dependency.relative_to(sc.ROOT))].add(name)
    reached = set(relevant)
    todo = deque(relevant)
    while todo:
        for dependent in dependents[todo.popleft()]:
            if dependent not in reached:
                reached.add(dependent)
                todo.append(dependent)
    split = _split_tests()
    tests = {
        f
        for f in reached
        if re.search(r"(^|/)(test_[^/]*|[^/]*_test)\.py$", f)
        and f.startswith("tests/")
        and not any(f == s or f.startswith(f"{s}/") for s in split)
    }
    return sorted({*tests, *ALWAYS})


def changed_files(base: str) -> list[str]:
    merge_base = subprocess.run(
        ["git", "merge-base", base, "HEAD"], cwd=sc.ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    out = subprocess.run(
        ["git", "diff", "--name-only", merge_base, "HEAD"], cwd=sc.ROOT, check=True, capture_output=True, text=True
    ).stdout
    return sorted(out.split())


if __name__ == "__main__":
    selected = affected(changed_files(sys.argv[1] if len(sys.argv) > 1 else "origin/master"))
    print("all" if selected is None else "\n".join(selected))
