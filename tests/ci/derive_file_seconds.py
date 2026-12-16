#!/usr/bin/env python3
"""Derives a time for each simulator test file that has no measured time, from the stage times of a master run.

    python3 tests/ci/derive_file_seconds.py MAKEFILE_REF  > tests/ci/derived_file_seconds.json

MAKEFILE_REF is the git ref whose Makefile still has the hand-kept SIM_<n>_TESTS lists (the groups the stage times
were measured on). For each group, the stage seconds minus the measured seconds of its files, minus the stage's fixed
cost, are spread over its files that have no measurement, in proportion to their number of test functions. A file in
two groups belongs to the first. Files in no list belong to the `sim` stage. A real measurement in
tests/ci/file_seconds.json always wins over a derived time (tests/ci/sim_groups.py reads both).
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGE_FIXED_SECONDS = 45.0  # container start, venv sync, JAX import and collection
# Stage wall seconds of the last green master run before the shards (push run m72xd, commit de6beeaa).
STAGE_SECONDS = {1: 459, 2: 839, 3: 401, 4: 3130, 5: 1013, 6: 1889, 7: 2317, 8: 1637, 9: 1659, 10: 2039, 11: 2724}
PINNED = re.compile(r"^(SIM_SLOW_\d_TESTS|SIM_PIPELINE_TESTS|UNIT_TESTS_IN_SPLIT_DIRS) (?::=|\+=)[ \t]*(.*)$", re.M)
EXTRA = (
    "tests/build/test_puppet_brain.py",
    "tests/generate/test_exploit_shadow.py",
    "tests/generate/test_sim_screen.py",
)


def tests_in(path: Path) -> int:
    return max(1, len(re.findall(r"^\s*(?:async )?def test_", path.read_text(), re.MULTILINE)))


def derive(makefile: str, measured: dict[str, float], root: Path = ROOT) -> dict[str, float]:
    groups: dict[int, list[str]] = {n: [] for n in STAGE_SECONDS}
    seen: set[str] = set()
    for n in range(2, 12):
        for line in re.findall(rf"^SIM_{n}_TESTS (?::=|\+=)[ \t]*(.*)$", makefile, re.M):
            for f in line.split():
                if f.endswith(".py") and f not in seen:
                    seen.add(f)
                    groups[n].append(f)
    pinned = {f for _, line in PINNED.findall(makefile) for f in line.split()}
    everything = {p.relative_to(root).as_posix() for p in (root / "tests" / "sim").glob("test_*.py")}
    everything.update(f for f in EXTRA if (root / f).is_file())
    groups[1] = sorted(everything - seen - pinned)
    derived: dict[str, float] = {}
    for n, listed in groups.items():
        files = [f for f in listed if (root / f).is_file()]
        free = [f for f in files if f not in measured]
        if not free:
            continue
        left = STAGE_SECONDS[n] - STAGE_FIXED_SECONDS - sum(measured.get(f, 0.0) for f in files)
        left = max(left, 0.1 * STAGE_SECONDS[n])
        weight = sum(tests_in(root / f) for f in free)
        for f in free:
            derived[f] = round(left * tests_in(root / f) / weight, 2)
    return dict(sorted(derived.items()))


if __name__ == "__main__":
    text = subprocess.run(
        ["git", "show", f"{sys.argv[1]}:Makefile"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    table = json.loads((ROOT / "tests/ci/file_seconds.json").read_text())
    print(json.dumps(derive(text, table), indent=2))
