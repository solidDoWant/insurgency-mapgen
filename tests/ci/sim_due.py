"""Whether a push run runs the simulator stages, or leaves them to a later push run.

    python3 -m tests.ci.sim_due      (a `skip` line of ci.yaml's prepare command for each stage left out)

The simulator stages take over an hour and master has one push slot, so running them on each merge kept every result of
master waiting. Now a push run runs them when they last ended over MAX_AGE_S ago. That run tests every merge since then,
and refills their part of the golden cache (the saved JAX compiles), which the pull request runs start from.
`SIM_STAGES_PERIODIC: "1"` in ci.yaml turns this on; without it every push run runs every stage.

When they last ended comes from the check runs of master's newest LOOKBACK commits. A run counts
when at least half of the stages passed. A run that died does not: ci-report marks its unfinished stages as failed.
They also run when GitHub or git does not answer.
Only the standard library: this runs before any environment exists.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from tests.ci import select_tests as st

SWITCH = "SIM_STAGES_PERIODIC"
REASON = "not tested in this run: a later push run tests these, some hours after the last one that did"
API = "https://api.github.com/repos/solidDoWant/insurgency-mapgen"
LOOKBACK = 60
# A run of the stages takes about 1.5 hours, so on a busy master they end about every 6.5 hours.
MAX_AGE_S = 5 * 3600


def stages() -> list[str]:
    """The simulator stages that have a test file to run."""
    empty = set(st.empty_stages())
    return [s for s in st.SPLIT_STAGES if (s == "sim" or s.startswith("sim-")) and s not in empty]


def ask(path: str) -> Any:
    request = urllib.request.Request(f"{API}/{path}")
    if os.environ.get("GITHUB_TOKEN"):
        request.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(request, timeout=20) as answer:
        return json.load(answer)


def newest_commits(head: str) -> list[str]:
    """`head` and the commits before it, newest first. From GitHub, because CI clones only one commit."""
    return [commit["sha"] for commit in ask(f"commits?sha={head}&per_page={LOOKBACK}")]


def check_runs(sha: str) -> list[dict[str, Any]]:
    return ask(f"commits/{sha}/check-runs?per_page=100")["check_runs"]


def ended(runs: list[dict[str, Any]], names: list[str]) -> float | None:
    """When the simulator stages of a commit ended, or None when too few of them passed."""
    wanted = {f"stage: {name}" for name in names}
    done = [r for r in runs if r["name"] in wanted and r.get("conclusion") in ("success", "failure")]
    if 2 * len({r["name"] for r in done if r["conclusion"] == "success"}) < len(wanted):
        return None
    return max(datetime.fromisoformat(r["completed_at"]).timestamp() for r in done)


def decide(
    commits: Iterable[str], names: list[str], now: float, read: Callable[[str], list[dict[str, Any]]] = check_runs
) -> tuple[bool, str]:
    """Whether the simulator stages run, and why. `commits` is newest first."""
    commits = list(commits)
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(commits), 8):
            for sha, runs in zip(commits[i : i + 8], pool.map(read, commits[i : i + 8]), strict=True):
                if (end := ended(runs, names)) is not None:
                    age = now - end
                    return age > MAX_AGE_S, f"they last ended {age / 3600:.1f} h ago, on {sha[:10]}"
    return True, f"no result of them in the last {len(commits)} commits"


def main() -> None:
    if os.environ.get(SWITCH) != "1":
        return
    names = stages()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        run, why = decide(newest_commits(head), names, time.time())
    except Exception as e:
        run, why = True, f"cannot tell when they last ended: {type(e).__name__}: {e}"
    print(f"prepare: the simulator stages {'run' if run else 'are skipped'} ({why})", file=sys.stderr)
    if not run:
        for name in names:
            print(f"{name} {REASON}")


if __name__ == "__main__":
    main()
