#!/usr/bin/env python3
"""Whether a master run that is already red should end now (ci.yaml `stop-check`, docs/dev/ci-guard.md).

Exits 0, with the reason as its only line of output, when all of this holds:
  - a newer commit is master's head, so another run waits for this one to end;
  - a test stage of this run failed with a named test that did not fail in the last runs of master. A test that was
    red before says nothing new, and with one red test every run would otherwise end early;
  - fewer than MAX_IN_A_ROW runs before this one ended early. A run that ends early leaves stages untested, so
    after that many the next run goes to its end.
Exits 1 otherwise, also when it cannot tell (no answer from git or the GitHub API): the run goes on.

ci-stages runs it with CI_FAILED_STAGES (the names of the failed stages) and CI_STAGE_LOGS (the folder with their logs).
"""

import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_runs  # noqa: E402

# The stages whose failure is a failed test. `lint`, `docs`, `scripts` and `perf` (a noisy wall-clock gate) don't end a run.
TEST_STAGE = re.compile(r"unit|solve|sim(-.+)?")
FAILED_TEST = re.compile(r"^(?:FAILED|ERROR) (tests/\S+)", re.MULTILINE)
# A stage that a time limit or a kill stopped can name the test it interrupted.
STOPPED = re.compile(r"stopped after its (?:hang guard|limit)|killed or crashed|ended with status 1[3-9]\d")
# ci-stages gives the stages of a run that this script ended this note, followed by the output below.
ENDED_EARLY = "stopped: a new test failure"
MAX_IN_A_ROW = 2
LOOKBACK = 100
# A stage that never runs (all its files paused) must not make the search read every commit.
RUNS_READ = 6


def failed_tests(text: str) -> set[str]:
    return set() if STOPPED.search(text) else set(FAILED_TEST.findall(text))


def output(run: dict) -> str:
    shown = run.get("output") or {}
    return "\n".join(shown.get(key) or "" for key in ("title", "summary", "text"))


def before() -> tuple[set[str], int]:
    """The tests that failed when each test stage last ran on master, and how many runs in a row ended early."""
    known: set[str] = set()
    seen: set[str] = set()
    in_a_row = 0
    counting = True
    wanted: set[str] = set()
    read = 0
    for sha in check_runs.commits_below_head(LOOKBACK):
        stages = {n: r for n, r in check_runs.stages(check_runs.of_commit(sha)).items() if TEST_STAGE.fullmatch(n)}
        ran = {n: r for n, r in stages.items() if r.get("conclusion") in ("success", "failure")}
        if not ran:
            continue  # no run, or a cancelled or superseded one
        if counting:
            counting = any(ENDED_EARLY in output(run) for run in stages.values())
            in_a_row += counting
        read += 1
        wanted |= set(stages)
        for name in set(ran) - seen:
            known |= set(FAILED_TEST.findall(output(ran[name])))
        seen |= set(ran)
        if not counting and (wanted <= seen or read >= RUNS_READ):
            break
    if not read:
        raise ValueError(f"no run of the {LOOKBACK} commits below has a result")
    return known, in_a_row


def newer_head() -> str:
    """Master's head when it is not the commit of this run, else an empty string."""
    head = subprocess.run(
        ["git", "ls-remote", "origin", "refs/heads/master"], check=True, capture_output=True, text=True, timeout=60
    ).stdout.split()
    own = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    return head[0] if head and head[0] != own else ""


def main() -> int:
    logs = Path(os.environ["CI_STAGE_LOGS"])
    failed: set[str] = set()
    for stage in os.environ["CI_FAILED_STAGES"].split():
        if TEST_STAGE.fullmatch(stage):
            failed |= failed_tests((logs / f"{stage}.log").read_text(errors="replace"))
    if not failed:
        return 1
    try:
        head = newer_head()
        if not head:
            return 1
        known, in_a_row = before()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"run-red: cannot tell: {error}", file=sys.stderr)
        return 1
    new = sorted(failed - known)
    if not new or in_a_row >= MAX_IN_A_ROW:
        return 1
    print(f"a new test failure and {head[:12]} waits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
