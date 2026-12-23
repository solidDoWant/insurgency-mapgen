"""Whether a push run is a quick one, or the full run of the day.

    python3 -m tests.ci.sim_due      (a `skip` line of ci.yaml's prepare command for each stage left out)

Every push to master runs `lint`, `unit` and the quick simulator groups (tests/ci/quick_tests.txt). The daily stages
(the other simulator groups, the slow and pipeline groups, `perf`) take hours and master has one push slot, so a push
run plays them only when the last full run started over MAX_AGE_S ago. That run tests every merge since then, and
refills the golden cache (the saved JAX compiles), which all runs start from. Nothing cancels it: later push runs wait.
`SIM_STAGES_PERIODIC: "1"` in ci.yaml turns this on; without it every push run runs every stage.

When the last full run started comes from the check runs of master's commits. One that was stopped at its time limit
counts too: without that a run that never fits its limit would start again at each merge and no quick run would get
the slot. The stages that it did not reach go first in the next full run (`$CI_SHARED_DIR/first-stages`, which
scripts/ci/memory-gate.sh reads). A run that died early does not count. When GitHub or git does not answer, the run is
a quick one: it still gives its result in time, and the next push asks again.
Only the standard library: this runs before any environment exists.
"""

import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tests.ci import select_tests as st
from tests.ci import sim_groups

SWITCH = "SIM_STAGES_PERIODIC"
REASON = "not tested in this run: the full run of the day tests these"
API = "https://api.github.com/repos/solidDoWant/insurgency-mapgen"
MAX_AGE_S = 24 * 3600
# A full run starts at most this long after its commit was merged: it waits behind the run that holds the push slot.
MAX_WAIT_S = 8 * 3600
MAX_PAGES = 5
# A full run that went on for this long counts, however many of its stages it reached.
LONG_RUN_S = 3600


def stages() -> list[str]:
    """The daily stages that have something to run."""
    empty = set(st.empty_stages())
    simulator = [s for s in st.SPLIT_STAGES if s == "sim" or s.startswith("sim-")]
    return [s for s in simulator if s not in empty and not sim_groups.is_quick_group(s)] + ["perf"]


def ask(path: str) -> Any:
    request = urllib.request.Request(f"{API}/{path}")
    if os.environ.get("GITHUB_TOKEN"):
        request.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(request, timeout=20) as answer:
        return json.load(answer)


def newest_commits(head: str, now: float) -> list[str]:
    """`head` and the commits before it that a full run of the last day can have tested, newest first. From GitHub,
    because CI clones only one commit."""
    since = datetime.fromtimestamp(now - MAX_AGE_S - MAX_WAIT_S, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    found: list[str] = []
    for page in range(1, MAX_PAGES + 1):
        query = urllib.parse.urlencode({"sha": head, "since": since, "per_page": 100, "page": page})
        commits = [commit["sha"] for commit in ask(f"commits?{query}")]
        found += commits
        if len(commits) < 100:
            break
    return found


def check_runs(sha: str) -> list[dict[str, Any]]:
    return ask(f"commits/{sha}/check-runs?per_page=100")["check_runs"]


def _time(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def full_run(runs: list[dict[str, Any]], names: list[str]) -> tuple[float, list[str]] | None:
    """When the full run of a commit started, and the stages it did not reach. None when it had none, or one that died
    early."""
    wanted = {f"stage: {name}" for name in names}
    # A stage that never ended is reported without its times, so GitHub gives it no duration.
    ran = {
        r["name"]: (_time(r["started_at"]), _time(r["completed_at"]))
        for r in runs
        if r["name"] in wanted
        and r.get("conclusion") in ("success", "failure")
        and r.get("started_at")
        and r.get("completed_at")
        and _time(r["completed_at"]) > _time(r["started_at"])
    }
    if not ran:
        return None
    start, end = min(s for s, _ in ran.values()), max(e for _, e in ran.values())
    if 2 * len(ran) < len(wanted) and end - start < LONG_RUN_S:
        return None
    return start, [name for name in names if f"stage: {name}" not in ran]


def decide(
    commits: Iterable[str], names: list[str], now: float, read: Callable[[str], list[dict[str, Any]]] = check_runs
) -> tuple[bool, str, list[str]]:
    """Whether this is the full run of the day, why, and the stages that the last one did not reach. `commits` is
    newest first."""
    commits = list(commits)
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(commits), 8):
            for sha, runs in zip(commits[i : i + 8], pool.map(read, commits[i : i + 8]), strict=True):
                if (last := full_run(runs, names)) is not None:
                    age = now - last[0]
                    return age > MAX_AGE_S, f"the last full run started {age / 3600:.1f} h ago, on {sha[:10]}", last[1]
    return True, f"no full run on the last {len(commits)} commits", []


def main() -> None:
    if os.environ.get(SWITCH) != "1":
        return
    names = stages()
    unreached: list[str] = []
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        now = time.time()
        full, why, unreached = decide(newest_commits(head, now), names, now)
    except Exception as e:
        full, why = False, f"cannot tell when the last full run was: {type(e).__name__}: {e}"
    print(f"prepare: this is {'the full run of the day' if full else 'a quick run'} ({why})", file=sys.stderr)
    if not full:
        for name in names:
            print(f"{name} {REASON}")
    elif unreached and os.environ.get("CI_SHARED_DIR"):
        print(f"prepare: these go first, the last full run did not reach them: {' '.join(unreached)}", file=sys.stderr)
        Path(os.environ["CI_SHARED_DIR"], "first-stages").write_text("\n".join(unreached) + "\n")


if __name__ == "__main__":
    main()
