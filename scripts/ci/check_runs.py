"""The check runs of master's commits, from the GitHub API, read once per CI run.

The stages of a run share the source tree, so the first one to need a commit saves the answer in
`.git/master-lane-checks` for the others. Only the standard library: scripts run this before any environment exists.
"""

import fcntl
import json
import os
import subprocess
import urllib.request
from pathlib import Path

CACHE = Path(".git") / "master-lane-checks"
STAGE = "stage: "


def of_commit(sha: str) -> list[dict]:
    """The check runs of one commit. Raises OSError or ValueError when the API does not answer."""
    api = os.environ.get("MASTER_LANE_API", "https://api.github.com")
    repo = os.environ.get("MASTER_LANE_REPO", "solidDoWant/insurgency-mapgen")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{sha}.json"
    with Path(f"{path}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return json.loads(path.read_text())
        request = urllib.request.Request(f"{api}/repos/{repo}/commits/{sha}/check-runs?per_page=100")
        if os.environ.get("GITHUB_TOKEN"):
            request.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
        with urllib.request.urlopen(request, timeout=20) as answer:
            found = json.load(answer).get("check_runs", [])
        part = Path(f"{path}.tmp")
        part.write_text(json.dumps(found))
        part.replace(path)
        return found


def stages(runs: list[dict]) -> dict[str, dict]:
    """The newest check run of each stage, by the stage's name (a stage run again posts another one)."""
    newest = sorted(runs, key=lambda run: run.get("id") or 0)
    return {run["name"].removeprefix(STAGE): run for run in newest if run.get("name", "").startswith(STAGE)}


def commits_below_head(limit: int) -> list[str]:
    """The commits on master's first-parent line below HEAD, newest first."""
    out = subprocess.run(
        ["git", "rev-list", "--first-parent", f"--max-count={limit}", "HEAD~1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return out.split()
