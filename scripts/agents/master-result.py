#!/usr/bin/env python3
"""Prints what is red on master: the newest quick result, and the newest result of each daily stage.

    python3 scripts/agents/master-result.py            # the newest quick result and the state of the daily stages
    python3 scripts/agents/master-result.py COMMIT     # the run of that commit

A push run plays the quick stages and a part of the daily ones (tests/ci/sim_due.py). It posts one check run per stage,
with the failing test names at the start of its text (ci-tools' ci-report). This reads them with `gh` and needs nothing
else than the clone. For a red daily stage it names the last commit on which the stage was green: what broke it came after that.
Exit status: 0 everything passed, 1 something failed, 2 no run found.
"""

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.ci import sim_due  # noqa: E402 - the path is set above

REPO = "repos/solidDoWant/insurgency-mapgen"
PAGES = 4
# A pytest summary line, or the header of a failed unittest (the `scripts` stage).
FAILED_TEST = re.compile(r"^(?:FAILED|ERROR) ([^\s(]\S*)|^(?:FAIL|ERROR): (\S+ \(\S+\))")
NOT_RUN = re.compile(r"^NOT RUN \S+: \d+ of \d+ tests$", re.M)
SHOWN = 40
Stages = dict[str, dict[str, Any]]
SUMS = ("quick", "daily")  # the stages that only sum up others


def ask(path: str) -> Any:
    out = subprocess.run(["gh", "api", f"{REPO}/{path}"], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def stage_runs(sha: str) -> Stages:
    """The newest check run of each stage of a commit."""
    found: Stages = {}
    for run in ask(f"commits/{sha}/check-runs?per_page=100")["check_runs"]:
        name = run["name"].removeprefix("stage: ")
        if name != run["name"] and (name not in found or run["id"] > found[name]["id"]):
            found[name] = run
    return found


def failed_tests(run: dict[str, Any]) -> list[str]:
    text = (run.get("output") or {}).get("text") or ""
    return list(dict.fromkeys(m[1] or m[2] for line in text.splitlines() if (m := FAILED_TEST.match(line))))


def failures(name: str, run: dict[str, Any], more: str = "") -> list[str]:
    tests = failed_tests(run)
    title = (run.get("output") or {}).get("title") or run["conclusion"]
    lines = [f"  {name}: " + (f"{len(tests)} failed" if tests else f"no failed test named: {title}") + more]
    text = (run.get("output") or {}).get("text") or ""
    lines += [f"    {missed}" for missed in dict.fromkeys(NOT_RUN.findall(text))]
    lines += [f"    {test}" for test in tests[:SHOWN]]
    return lines + ([f"    and {len(tests) - SHOWN} more"] if len(tests) > SHOWN else [])


def is_bad(run: dict[str, Any]) -> bool:
    return run.get("conclusion") not in (None, "success", "skipped", "neutral")


def report(title: str, stages: Stages) -> tuple[list[str], bool]:
    """The lines to print for the stages of one run, and whether one failed."""
    stages = {name: run for name, run in stages.items() if name not in SUMS}
    counts: dict[str, int] = {}
    for run in stages.values():
        result = run.get("conclusion") or "running"
        counts[result] = counts.get(result, 0) + 1
    lines = [f"{title}: " + ", ".join(f"{n} {result}" for result, n in sorted(counts.items()))]
    bad = sorted(name for name, run in stages.items() if is_bad(run))
    for name in bad:
        lines += failures(name, stages[name])
    return lines, bool(bad)


def report_daily(history: list[tuple[str, Stages]], daily: list[str], now: float) -> tuple[list[str], bool]:
    """The newest result of each daily stage. `history` is newest first. As in sim_due, a result belongs to the test
    files that the stage had, whatever its number was then."""
    files = sim_due.files_now(daily)
    found = []
    for sha, stages in history:
        ended = sim_due.ended_stages(list(stages.values()))
        then = sim_due.files_at(sha) if ended else {}
        # The check run of each of today's stages, under the name that it had then.
        by_files = {listed: name for name, listed in then.items() if name in ended}
        runs = {name: stages[by_files[listed]] for name, listed in files.items() if listed in by_files}
        found.append((sha, runs, sim_due.results_of(ended, then, files)))
    red: list[str] = []
    green, old, never = 0, 0, []
    for name in daily:
        results = [(sha, runs[name], ended[name]) for sha, runs, ended in found if name in ended]
        if not results:
            never.append(name)
            continue
        sha, run, (end, passed) = results[0]
        old += now - end > sim_due.MAX_AGE_S
        if passed:
            green += 1
            continue
        last = next((s for s, _, (_, ok) in results if ok), None)
        since = f"last green on {last[:10]}" if last else f"not green on the last {len(history)} commits"
        red += failures(name, run, f", on {sha[:10]}, {since}")
    lines = [f"daily stages: {green} green, {len(daily) - green - len(never)} red, {len(never)} without a result"]
    if old:
        lines.append(f"  {old} of these results are over a day old")
    if never:
        lines.append(f"  without a result: {' '.join(never)}")
    return lines + red, bool(red)


def commits() -> list[dict[str, Any]]:
    return [c for page in range(1, PAGES + 1) for c in ask(f"commits?sha=master&per_page=100&page={page}")]


def main(argv: list[str]) -> int:
    if argv:
        stages = stage_runs(argv[0])
        if not stages:
            print(f"no push run has reported a stage of {argv[0][:10]}")
            return 2
        lines, bad = report(f"run of {argv[0][:10]}", stages)
        print("\n".join(lines))
        return int(bad)
    daily = sim_due.stages()
    since = datetime.fromisoformat(sim_due.FULL_SINCE).timestamp()
    shas = [
        c["sha"] for c in commits() if datetime.fromisoformat(c["commit"]["committer"]["date"]).timestamp() >= since
    ]
    sim_due.fetch(shas)
    with ThreadPoolExecutor(8) as pool:
        history = list(zip(shas, pool.map(stage_runs, shas), strict=True))
    for sha, stages in history:
        quick = {name: run for name, run in stages.items() if name not in daily}
        if (quick.get("unit") or {}).get("conclusion") in ("success", "failure"):
            lines, quick_bad = report(f"quick stages on {sha[:10]}", quick)
            break
    else:
        print(f"no quick result on the last {len(shas)} commits")
        return 2
    print("\n".join(lines))
    lines, daily_bad = report_daily(history, daily, time.time())
    print("\n".join(lines))
    return int(quick_bad or daily_bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
