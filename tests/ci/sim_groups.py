#!/usr/bin/env python3
"""Shards the simulator test files over the numbered `sim` stages, from their measured times.

    python3 tests/ci/sim_groups.py N      # the files of group N, one path per line (1 is the `sim` stage)

Every file under tests/sim (and the few outside it that play the simulator) lands in exactly one group, so a new
file can never be left out of every stage. Files a stage must keep (the slow and pipeline groups, which have their
own worker counts and memory plans, and the light files that run in `unit`) stay in their hand-kept Makefile lists
and are left out here. The rest are placed longest first on the group with the least time so far, by the seconds in
tests/ci/file_seconds.json, else the time derived from a master stage time (tests/ci/derive_file_seconds.py, in
tests/ci/derived_file_seconds.json), else the number of test functions times a per-test estimate.
The result depends only on the file names, the table and the Makefile lists, so it is the same on every run.

This module reads only the standard library, so the Makefile can run it before the venv exists.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = 11
# Files outside tests/sim that play the simulator, so they run in the sim stages and not in `unit`.
EXTRA_FILES = (
    "tests/build/test_puppet_brain.py",
    "tests/generate/test_exploit_shadow.py",
    "tests/generate/test_sim_screen.py",
)
# Makefile lists that keep their files out of the shards.
PINNED = re.compile(r"^(SIM_SLOW_\d_TESTS|SIM_PIPELINE_TESTS|UNIT_TESTS_IN_SPLIT_DIRS) (?::=|\+=)[ \t]*(.*)$", re.M)
SECONDS_PER_TEST = 6.5  # the estimate for a file with no measured time (same value as tests/ci/select_tests.py)


def pinned_files(makefile_text: str) -> set[str]:
    return {path for _, line in PINNED.findall(makefile_text) for path in line.split() if path.endswith(".py")}


def candidates(root: Path, pinned: set[str]) -> list[str]:
    found = {p.relative_to(root).as_posix() for p in (root / "tests" / "sim").glob("test_*.py")}
    found.update(f for f in EXTRA_FILES if (root / f).is_file())
    return sorted(found - pinned)


def cost(root: Path, path: str, table: dict[str, float]) -> float:
    if path in table:
        return table[path]
    tests = len(re.findall(r"^\s*(?:async )?def test_", (root / path).read_text(), re.MULTILINE))
    return max(1, tests) * SECONDS_PER_TEST


def shard(root: Path = ROOT, groups: int = GROUPS) -> list[list[str]]:
    """The files of each group, group 1 first; each group's files are sorted by path."""
    pinned = pinned_files((root / "Makefile").read_text())
    table_file = root / "tests" / "ci" / "file_seconds.json"
    derived_file = root / "tests" / "ci" / "derived_file_seconds.json"
    table = {k: float(v) for k, v in json.loads(derived_file.read_text()).items()} if derived_file.is_file() else {}
    if table_file.is_file():
        table.update({k: float(v) for k, v in json.loads(table_file.read_text()).items()})
    files = candidates(root, pinned)
    costs = {f: cost(root, f, table) for f in files}
    loads = [0.0] * groups
    bins: list[list[str]] = [[] for _ in range(groups)]
    for f in sorted(files, key=lambda f: (-costs[f], f)):
        i = min(range(groups), key=lambda g: (loads[g], g))
        loads[i] += costs[f]
        bins[i].append(f)
    return [sorted(b) for b in bins]


def group(number: int, root: Path = ROOT) -> list[str]:
    if not 1 <= number <= GROUPS:
        raise ValueError(f"sim group {number} is not between 1 and {GROUPS}")
    return shard(root)[number - 1]


if __name__ == "__main__":
    print("\n".join(group(int(sys.argv[1]))))
