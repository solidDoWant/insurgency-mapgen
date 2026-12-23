#!/usr/bin/env python3
"""Prints the result of master's newest quick run and newest full run: what failed, by test name.

    python3 scripts/agents/master-result.py            # the newest of each
    python3 scripts/agents/master-result.py COMMIT     # the run of that commit

A push run posts one check run per stage, with the failing test names at the start of its text (ci-tools' ci-report).
This reads them with `gh` and needs nothing else. Exit status: 0 everything passed, 1 something failed, 2 no run found.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.ci import sim_due  # noqa: E402 - the path is set above

REPO = "repos/solidDoWant/insurgency-mapgen"
COMMITS = 100
# A pytest summary line, or the header of a failed unittest (the `scripts` stage).
FAILED_TEST = re.compile(r"^(?:FAILED|ERROR) ([^\s(]\S*)|^(?:FAIL|ERROR): (\S+ \(\S+\))")
SHOWN = 40


def ask(path: str) -> Any:
    out = subprocess.run(["gh", "api", f"{REPO}/{path}"], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def stage_runs(sha: str) -> dict[str, dict[str, Any]]:
    """The newest check run of each stage of a commit."""
    found: dict[str, dict[str, Any]] = {}
    for run in ask(f"commits/{sha}/check-runs?per_page=100")["check_runs"]:
        name = run["name"].removeprefix("stage: ")
        if name != run["name"] and (name not in found or run["id"] > found[name]["id"]):
            found[name] = run
    return found


def kind(stages: dict[str, dict[str, Any]], daily: list[str]) -> str | None:
    """`quick`, `full`, or None when the run played no stage (a newer commit replaced it) or has not ended."""
    if sim_due.full_run(list(stages.values()), daily) is not None:
        return "full"
    ran = [name for name, run in stages.items() if run.get("conclusion") in ("success", "failure")]
    return "quick" if "unit" in ran and not set(ran) & set(daily) else None


def failed_tests(run: dict[str, Any]) -> list[str]:
    text = (run.get("output") or {}).get("text") or ""
    return list(dict.fromkeys(m[1] or m[2] for line in text.splitlines() if (m := FAILED_TEST.match(line))))


def report(sha: str, what: str, stages: dict[str, dict[str, Any]]) -> tuple[list[str], bool]:
    """The lines to print for one run, and whether it failed."""
    by_result: dict[str, list[str]] = {}
    for name, run in sorted(stages.items()):
        by_result.setdefault(run.get("conclusion") or "running", []).append(name)
    counts = ", ".join(f"{len(names)} {result}" for result, names in sorted(by_result.items()))
    lines = [f"{what} run of {sha[:10]}: {counts}"]
    bad = [
        name
        for result, names in by_result.items()
        if result not in ("success", "skipped", "neutral", "running")
        for name in names
    ]
    for name in sorted(bad):
        tests = failed_tests(stages[name])
        title = (stages[name].get("output") or {}).get("title") or stages[name]["conclusion"]
        lines.append(f"  {name}: " + (f"{len(tests)} failed" if tests else f"no failed test named: {title}"))
        lines += [f"    {test}" for test in tests[:SHOWN]]
        if len(tests) > SHOWN:
            lines.append(f"    and {len(tests) - SHOWN} more")
    return lines, bool(bad)


def main(argv: list[str]) -> int:
    daily = sim_due.stages()
    if argv:
        stages = stage_runs(argv[0])
        if not stages:
            print(f"no push run has reported a stage of {argv[0][:10]}")
            return 2
        lines, bad = report(argv[0], kind(stages, daily) or "unfinished or replaced", stages)
        print("\n".join(lines))
        return int(bad)
    found: dict[str, bool] = {}
    for commit in ask(f"commits?sha=master&per_page={COMMITS}"):
        stages = stage_runs(commit["sha"])
        what = kind(stages, daily)
        if what is None or what in found:
            continue
        lines, found[what] = report(commit["sha"], what, stages)
        print("\n".join(lines))
        if len(found) == 2:
            break
    for what in {"quick", "full"} - set(found):
        print(f"no {what} run on the last {COMMITS} commits")
    return 2 if not found else int(any(found.values()))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
