#!/usr/bin/env python3
"""Shards the simulator test files over the numbered `sim` stages, from their measured times.

    python3 tests/ci/sim_groups.py N      # the files of group N, one path per line (1 is the `sim` stage)

Every file under tests/sim (and the few outside it that play the simulator) lands in exactly one group, so a new
file can never be left out of every stage. Files a stage must keep (the slow and pipeline groups, which have their
own worker counts and memory plans, and the light files that run in `unit`) stay in their hand-kept Makefile lists
and are left out here, and so are the paused files of tests/paused_model_tests.txt, which no stage runs. The rest
are placed longest first on the group with the least time so far, by the seconds in tests/ci/file_seconds.json
(from the `test file times` of the master stage logs; `make refresh-stage-tables` brings it up to date). The files
with no time there come after those, by the number of test functions times a per-test estimate. No group may plan
more than MAX_GROUP_SECONDS, under half of the 1,800 s hang guard of its stage in ci.yaml.

The first QUICK_GROUPS groups hold the files of tests/ci/quick_tests.txt and nothing else, the first PARITY_GROUPS of
them the parity tests: every push to master runs them. The other groups, the slow and pipeline groups and `perf` run in
parts, about once a day each (tests/ci/sim_due.py).

This module reads only the standard library, so the Makefile can run it before the venv exists.
"""

import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = 57
# `sim` to `sim-5`: the groups that every push to master runs. Three stages fit the pod at once, so with `unit` these
# play in two rounds of about the same length.
QUICK_GROUPS = 5
# The first of them hold the parity tests and nothing else, and start before the others (scripts/ci/memory-gate.sh):
# whether the three levels play the same rules is the most important answer of a run.
PARITY_GROUPS = 4
PARITY = "tests/sim/test_parity_"
# Files outside tests/sim that play the simulator, so they run in the sim stages and not in `unit`.
EXTRA_FILES = (
    "tests/build/test_puppet_brain.py",
    "tests/generate/test_exploit_shadow.py",
    "tests/generate/test_sim_screen.py",
)
# Makefile lists that keep their files out of the shards.
PINNED = re.compile(r"^(SIM_SLOW_\d_TESTS|SIM_PIPELINE_TESTS|UNIT_TESTS_IN_SPLIT_DIRS) (?::=|\+=)[ \t]*(.*)$", re.M)
STAGE_FIXED_SECONDS = 45  # a stage's container start, venv sync, JAX import and collection
# A group's planned file seconds plus STAGE_FIXED_SECONDS stay under it. Under half of the hang guard: the same files
# took 2.06 times as long in one master run as in the run before it (2026-12-22, three stages at once in both), and
# that run stopped four of its first six stages at the guard, which planned 990 s each.
MAX_GROUP_SECONDS = 800
SECONDS_PER_TEST = 6.5  # the estimate for a file with no measured time (same value as tests/ci/select_tests.py)
# The model and training tests that no CI stage runs for now (`make test-paused-models` runs them).
PAUSED_FILE = "tests/paused_model_tests.txt"
# The simulator tests that every push to master runs.
QUICK_FILE = "tests/ci/quick_tests.txt"


def _listed(path: Path) -> frozenset[str]:
    if not path.is_file():
        return frozenset()
    return frozenset(line.split("#", 1)[0].strip() for line in path.read_text().splitlines()) - {""}


def paused(root: Path = ROOT) -> frozenset[str]:
    """The test files tests/paused_model_tests.txt lists (empty when it is missing)."""
    return _listed(root / PAUSED_FILE)


def quick(root: Path = ROOT) -> frozenset[str]:
    """The simulator test files that every push to master runs (empty when the list is missing)."""
    return _listed(root / QUICK_FILE)


def is_quick_group(stage: str) -> bool:
    """Whether `stage` is a numbered simulator stage that every push to master runs."""
    number = re.fullmatch(r"sim(?:-(\d+))?", stage)
    return number is not None and int(number[1] or 1) <= QUICK_GROUPS


def pinned_files(makefile_text: str) -> set[str]:
    return {path for _, line in PINNED.findall(makefile_text) for path in line.split() if path.endswith(".py")}


def is_candidate(path: str) -> bool:
    """Whether the file can land in a group (a pinned or paused one, which cannot, also matches)."""
    return path in EXTRA_FILES or re.fullmatch(r"tests/sim/test_[^/]*\.py", path) is not None


def candidates(root: Path, pinned: set[str]) -> list[str]:
    found = {p.relative_to(root).as_posix() for p in (root / "tests" / "sim").glob("test_*.py")}
    found.update(f for f in EXTRA_FILES if (root / f).is_file())
    return sorted(found - pinned - paused(root))


def simulator_files(root: Path = ROOT) -> list[str]:
    """Every simulator test file that CI runs, in the groups or in a pinned stage (with the smoke tests, which are not
    under tests/sim), without the paused files and the ones of the `unit` stage. scripts/agents/master-sim-run.py runs
    them."""
    in_unit = {
        path
        for name, line in PINNED.findall((root / "Makefile").read_text())
        if name == "UNIT_TESTS_IN_SPLIT_DIRS"
        for path in line.split()
    }
    smoke = {p.relative_to(root).as_posix() for p in (root / "tests" / "smoke").glob("test_*.py")}
    return sorted({*candidates(root, in_unit), *smoke - paused(root)})


def cost(root: Path, path: str, table: dict[str, float]) -> float:
    if path in table:
        return table[path]
    tests = len(re.findall(r"^\s*(?:async )?def test_", (root / path).read_text(), re.MULTILINE))
    return max(1, tests) * SECONDS_PER_TEST


def shard(root: Path = ROOT, groups: int = GROUPS) -> list[list[str]]:
    """The files of each group, group 1 first; each group's files are sorted by path."""
    pinned = pinned_files((root / "Makefile").read_text())
    table_file = root / "tests" / "ci" / "file_seconds.json"
    table = {k: float(v) for k, v in json.loads(table_file.read_text()).items()} if table_file.is_file() else {}
    files = candidates(root, pinned)
    costs = {f: cost(root, f, table) for f in files}
    every_push = quick(root)
    # With no quick file (a test's small tree, or a commit from before the list) every group takes any file.
    split = min(QUICK_GROUPS, groups - 1) if every_push & set(files) else 0
    loads = [0.0] * groups
    bins: list[list[str]] = [[] for _ in range(groups)]
    # Files with a measured time go first, so a new file joins the groups without moving any of them.
    for f in sorted(files, key=lambda f: (f not in table, -costs[f], f)):
        if f not in every_push:
            choice = range(split, groups)
        elif split == QUICK_GROUPS:
            choice = range(PARITY_GROUPS) if f.startswith(PARITY) else range(PARITY_GROUPS, split)
        else:
            choice = range(split)
        i = min(choice, key=lambda g: (loads[g], g))
        loads[i] += costs[f]
        bins[i].append(f)
    return [sorted(b) for b in bins]


def shard_at(commit: str, root: Path = ROOT) -> list[list[str]]:
    """The groups as they were at `commit`, by today's rules."""
    paths = ("Makefile", "tests/sim/", "tests/ci/", PAUSED_FILE, *EXTRA_FILES)
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit, *paths],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    archive = subprocess.run(["git", "archive", commit, *listed], cwd=root, check=True, capture_output=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        return shard(Path(tmp))


def planned_seconds(files: list[str], root: Path = ROOT) -> float:
    """The seconds a stage plans for these files, its fixed cost included."""
    table_file = root / "tests" / "ci" / "file_seconds.json"
    table = {k: float(v) for k, v in json.loads(table_file.read_text()).items()} if table_file.is_file() else {}
    return STAGE_FIXED_SECONDS + sum(cost(root, f, table) for f in files)


def group(number: int, root: Path = ROOT) -> list[str]:
    if not 1 <= number <= GROUPS:
        raise ValueError(f"sim group {number} is not between 1 and {GROUPS}")
    return shard(root)[number - 1]


if __name__ == "__main__":
    print("\n".join(group(int(sys.argv[1]))))
