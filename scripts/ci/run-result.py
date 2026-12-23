#!/usr/bin/env python3
"""One result for the quick stages of a push run, and one for its daily stages.

    scripts/ci/run-result.py quick|daily

Two stages of ci.yaml run this, so the commit gets the check runs `stage: quick` and `stage: daily`, and a red
daily stage does not hide what the quick ones say. Each waits until its stages have ended, prints a table with the
seconds that JAX compiled in each, then the failed tests and the files that a stopped stage did not run
(scripts/ci/stage-not-run.sh), and fails when one of its stages failed. The daily one ends with how many of the daily stages the run played. When it played
none, it is reported as skipped, not as passed.

The stages of a run write into one folder: ci-stages puts `STAGE.start`, `STAGE.log` and `STAGE.exit` (0, a status, or
`skipped`) beside the file that STAGE_TABLE_FILE names. The daily stages are those in `$CI_SHARED_DIR/part-stages`.
"""

import os
import re
import sys
import time
from pathlib import Path

RESULTS = ("quick", "daily")
FAILED_TEST = re.compile(r"^(?:FAILED|ERROR) [^\s(]\S*")
TABLE = re.compile(r"^::: stage-table: \S+ wall (\S+) s, cpu (\S+) s, peak (\S+) MiB(?:, queued (\S+) s)?", re.M)
COMPILES = re.compile(r"^jax compiles: (\d+) cache hits, (\d+) cache misses, \d+ .* taking ([0-9.]+) s", re.M)
NOT_RUN = re.compile(r"^NOT RUN \S+: \d+ of \d+ tests$")
STOPPED = re.compile(r"^(?:\S+ stage stopped |ci-stages: stopped |=== no test ran: ).*")
SETTLE_SECONDS = float(os.environ.get("RUN_RESULT_SETTLE", "60"))
POLL_SECONDS = float(os.environ.get("RUN_RESULT_POLL", "5"))
SHOWN = 100


def part_stages() -> set[str]:
    path = Path(os.environ.get("CI_SHARED_DIR", "/nonexistent"), "part-stages")
    return set(path.read_text().split()) if path.is_file() else set()


def members(out: Path, kind: str) -> list[str]:
    """The stages of this result that ci-stages has started."""
    part = part_stages()
    names = {p.stem for p in out.glob("*.start")} - set(RESULTS)
    return sorted(n for n in names if (n in part) == (kind == "daily"))


def ended(out: Path, name: str) -> str | None:
    path = out / f"{name}.exit"
    return (path.read_text().strip() or None) if path.is_file() else None


def row(name: str, status: str, log: str) -> str:
    table = TABLE.findall(log)
    wall, cpu, _, queued = table[-1] if table else ("-", "-", "-", "")
    ran = str(int(wall) - int(queued)) if wall.isdigit() and queued.isdigit() else wall
    compiled = COMPILES.findall(log)
    missed = sum(int(m) for _, m, _ in compiled)
    seconds = sum(float(s) for _, _, s in compiled)
    result = {"0": "passed", "skipped": "not run"}.get(status, "FAILED STAGE")
    return f"{name:16} {result:12} {ran:>6} {cpu:>6} {seconds:>10.0f} {missed:>8}"


def main(kind: str) -> int:
    out = Path(os.environ["STAGE_TABLE_FILE"]).parent
    time.sleep(SETTLE_SECONDS)  # ci-stages starts the containers one after another
    while any(ended(out, name) is None for name in members(out, kind)):
        time.sleep(POLL_SECONDS)
    results = {name: ended(out, name) or "?" for name in members(out, kind)}
    if not results:
        print(f"no {kind} stage was started; the log of the prepare command says why")
        return 1
    print(f"{'stage':16} {'result':12} {'ran s':>6} {'cpu s':>6} {'compile s':>10} {'compiled':>8}")
    failed: dict[str, list[str]] = {}
    missing: dict[str, list[str]] = {}
    for name, status in results.items():
        path = out / f"{name}.log"
        log = path.read_text(errors="replace") if path.is_file() else ""
        print(row(name, status, log))
        if status not in ("0", "skipped"):
            missing[name] = [line for line in log.splitlines() if NOT_RUN.match(line) or STOPPED.match(line)]
            failed[name] = list(dict.fromkeys(m[0] for line in log.splitlines() if (m := FAILED_TEST.match(line))))
    for name, tests in failed.items():
        print(f"stage {name} failed" + ("" if tests or missing[name] else ", and its log names no test"))
        if missing[name]:
            print(f"INCOMPLETE: stage {name} was stopped, so these say nothing about this commit:")
            print("\n".join(missing[name]))
        print("\n".join(tests[:SHOWN]))
    if kind == "daily":
        played = sum(status != "skipped" for status in results.values())
        note = f"this run played {played} of {len({p.stem for p in out.glob('*.start')} - set(RESULTS))} daily stages"
        print(note)
        if not played:
            # ci-stages reports a stage that ends with a status and leaves this file as skipped, with its text.
            Path(os.environ["STAGE_TABLE_FILE"]).with_suffix(".ended-early").write_text(f"{note}\n")
            return 75
    return int(bool(failed))


if __name__ == "__main__":
    if sys.argv[1:] not in ([RESULTS[0]], [RESULTS[1]]):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
