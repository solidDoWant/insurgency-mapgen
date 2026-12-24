"""The memory a pull request's split stage plans from the test files it runs.

A pull request runs a split stage's files in one pytest worker, one file after another, so the stage peaks
at about the peak of its heaviest file. A fixed plan per stage has to cover the heaviest file the stage can
get, which kept every stage from starting beside another. The table `file_peaks.json` holds the measured peak
of each test file in MiB: the `::: stage-table` peak of a pull request stage that ran that file alone (the
highest such run), or, for a file never run alone, the lowest peak of the stages that ran it with others
(each is at least the file's own peak).

A stage that runs several files can also reach the release limit of tests/conftest.py (the process keeps the
compiled loops of earlier files until it passes 1.5 GiB) plus the next test's own growth, so it plans at
least `SEVERAL_FILES_MIB`.

A file with no entry is unmeasured, and no peak is guessed for it: a pull request stage that runs one plans its row
in `pull_request_mib` of scripts/ci/memory-gate.sh, the careful default (3,161 MiB for the sharded stages). The
entries of 2026-12-24 also come from master run logs and from the agents' one-file runs (anonymous memory of the
process tree); a bound taken from a shared stage is only written when it is under that default.

Usage:
  python3 -m tests.ci.file_peaks plan FILE...     print the plan in MiB, or nothing when a file has no peak
  python3 -m tests.ci.file_peaks --record LOG...  replace the peaks of the files these CI logs measured
"""

import json
import math
import re
import sys
from pathlib import Path

TABLE = Path(__file__).with_name("file_peaks.json")
# The memory gate's margin over a measured peak, as for its table of pull request peaks.
MARGIN = 1.1
# The release limit of tests/conftest.py (1,536 MiB) plus 512 MiB for the next test's growth.
SEVERAL_FILES_MIB = 2048

_SELECTED = re.compile(r"^fast-lane: (\S+) runs only the test files that reach the changed files")
_TABLE_LINE = re.compile(r"::: stage-table: (\S+) wall \d+ s, cpu \S+ s, peak (\d+) MiB")


def load() -> dict[str, int]:
    if not TABLE.is_file():
        return {}
    return {k: int(v) for k, v in json.loads(TABLE.read_text()).items()}


def plan(files: list[str], table: dict[str, int] | None = None) -> int | None:
    """The plan in MiB for a stage that runs `files`, rounded up to 64 MiB; None when a file has no peak."""
    peaks = load() if table is None else table
    if not files or any(f not in peaks for f in files):
        return None
    mib = math.ceil(max(peaks[f] for f in files) * MARGIN / 64) * 64
    return max(mib, SEVERAL_FILES_MIB) if len(files) > 1 else mib


def measured_runs(log: str) -> list[tuple[list[str], int]]:
    """The (test files, peak MiB) of each split stage a pull request log shows."""
    runs: list[tuple[list[str], int]] = []
    files: dict[str, list[str]] = {}
    collecting: list[str] | None = None
    for line in log.splitlines():
        if collecting is not None:
            if line.startswith("tests/"):
                collecting.append(line.strip())
                continue
            collecting = None
        if m := _SELECTED.match(line):
            collecting = files[m.group(1)] = []
        elif (m := _TABLE_LINE.search(line)) and files.get(m.group(1)):
            runs.append((files.pop(m.group(1)), int(m.group(2))))
    return runs


def peaks_of(runs: list[tuple[list[str], int]]) -> dict[str, int]:
    """Each file's peak: the highest of its runs alone, else the lowest of the runs it shared."""
    alone: dict[str, int] = {}
    shared: dict[str, int] = {}
    for files, peak in runs:
        if len(files) == 1:
            alone[files[0]] = max(peak, alone.get(files[0], 0))
        else:
            for f in files:
                shared[f] = min(peak, shared.get(f, peak))
    return {**shared, **alone}


def record(logs: list[str]) -> None:
    table = load()
    table.update(peaks_of([run for log in logs for run in measured_runs(log)]))
    TABLE.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n")


def main(argv: list[str]) -> int:
    if argv[:1] == ["plan"]:
        mib = plan(argv[1:])
        if mib is not None:
            print(mib)
        return 0
    if argv[:1] == ["--record"] and len(argv) > 1:
        record([Path(p).read_text(errors="replace") for p in argv[1:]])
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
