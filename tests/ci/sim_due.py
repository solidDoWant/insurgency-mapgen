"""Which daily stages a daily run plays: the ones that are due, the most important first.

    python3 -m tests.ci.sim_due      (a `skip` line of ci.yaml's prepare command for each stage left out)

Every push to master starts a quick run (.tekton/push.yaml: `lint`, `unit`, the simulator groups of
tests/ci/quick_tests.txt) and a daily run (.tekton/push-daily.yaml: the other simulator groups, the slow and pipeline
groups, `perf`). The daily stages take hours, so a daily run plays the ones that are due: a change touched it, its last
result is a failure, or it has no result in the last DUE_AGE_S. They start in the order of the list. When a newer push
waits, the run starts no more stages after a while (scripts/ci/memory-gate.sh) and the next one goes on, so the stages
without a result come first, the never played and longest ones before the others: every change touches nearly every
stage, and with touched and failed ones first the end of the list is never reached. Without a newer push the run goes on
through the list, up to LONG_SECONDS.
`SIM_STAGES_PERIODIC: "1"` in ci.yaml turns this on; without it a daily run runs every daily stage.

A change touches a stage when a test file of it changed, imports a changed file itself, names a changed data file, or
stands beside the changed file in tests/ci/must_tests.txt. (Through other modules nearly every simulator test reaches
nearly every change, which would choose nothing.) A stage counts as touched until it has run, for two runs at most.

A result belongs to a list of test files, not to a stage's number: it counts for the stage that has that list now, also
when the files have been shared out again since. The list of a commit is worked out by the code of that commit.

The results come from the check runs of master's commits, and the changed files from GitHub's comparison of two
commits, because CI clones only one; the older commits are fetched for their lists. The part goes to
`$CI_SHARED_DIR/part-stages`, which scripts/ci/memory-gate.sh and scripts/ci/master-lane.sh read. When GitHub does
not answer, the run plays nothing, and its `daily` stage fails (scripts/ci/run-result.py), so that a lasting fault
is seen.
Only the standard library: this runs before any environment exists.
"""

import functools
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tests.ci import quick_plan, sim_groups
from tests.ci import select_tests as st

SWITCH = "SIM_STAGES_PERIODIC"
REASON = "not tested in this run: each daily run tests the stages that are due"
API = "https://api.github.com/repos/solidDoWant/insurgency-mapgen"
MUST_FILE = "tests/ci/must_tests.txt"
# No stage's result is to be older than this.
MAX_AGE_S = 24 * 3600
# A stage is due at half of that: a round of all stages takes many daily runs (14 to 20 hours of runs one after another on
# 2026-12-24), so one that waits until its result is a day old is played hours later than that.
DUE_AGE_S = MAX_AGE_S // 2
# What the run tools write in the report of a stage that they stop before the run's time limit (a stage that passes its
# own hang guard says something else).
RUN_LIMIT = "stopped after its limit: the run's time limit"
FAILED_TEST = re.compile(r"^(FAILED|ERROR) ", re.M)
LONG_SECONDS = 140 * 60
# A run starts at most this long after its commit was merged: it waits behind the run that holds the push slot.
MAX_WAIT_S = 8 * 3600
MAX_PAGES = 5
# Before this a run of master could play a part of a stage's tests and report it as the stage, so no result counts.
FULL_SINCE = "2026-12-23T09:13:18Z"
# Prints the test files of each daily simulator stage of the tree it runs in, by that tree's own rules.
LIST_STAGES = """
import json, sys
sys.path.insert(0, ".")
from tests.ci import select_tests as st, sim_groups
names = [s for s in st.SPLIT_STAGES if s == "sim" or s.startswith("sim-")]
print(json.dumps({s: sorted(st.stage_tests(s)) for s in names if not sim_groups.is_quick_group(s)}))
"""
# The title of a stage's check run. The report at the end of a run gives a check run the time of the report as its start
# and its end, so for those the length of the stage stands only here.
TOOK = re.compile(r" (?:passed|failed) in (\d+)s$")
# A test file that must_tests.txt names for a changed file counts as much as this many that only import it.
MUST_WEIGHT = 10

Runs = list[dict[str, Any]]
# The test files of each stage. `perf` has none and stands for itself.
Files = Mapping[str, frozenset[str]]
Ends = dict[str, tuple[float, bool]]


@dataclass
class Result:
    """The newest result of a stage."""

    age: float  # seconds since it ended
    passed: bool
    run: int  # 0 for the newest commit with a run, 1 for the one before it, ...


@dataclass
class History:
    last: dict[str, Result] = field(default_factory=dict)
    # The commits on which a daily stage ran, newest first.
    played: list[str] = field(default_factory=list)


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
    """`head` and the commits before it that a run of the last day can have tested, newest first."""
    oldest = max(now - MAX_AGE_S - MAX_WAIT_S, _time(FULL_SINCE))
    since = datetime.fromtimestamp(oldest, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    found: list[str] = []
    for page in range(1, MAX_PAGES + 1):
        query = urllib.parse.urlencode({"sha": head, "since": since, "per_page": 100, "page": page})
        commits = [commit["sha"] for commit in ask(f"commits?{query}")]
        found += commits
        if len(commits) < 100:
            break
    return found


def check_runs(sha: str) -> Runs:
    return ask(f"commits/{sha}/check-runs?per_page=100")["check_runs"]


def changed_files(base: str, head: str) -> list[str]:
    """The files that differ between two commits (GitHub names at most 300)."""
    return [f["filename"] for f in ask(f"compare/{base}...{head}")["files"]]


def _time(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def ended_stages(runs: Runs) -> Ends:
    """When each stage of a commit ended (or was reported, at the end of its run), and whether it passed. A stage that
    was skipped, or that never ended (its check run has no length, and names none), is left out."""
    found: Ends = {}
    for r in sorted(runs, key=lambda r: r.get("id") or 0):
        name = r["name"].removeprefix("stage: ")
        if name == r["name"] or r.get("conclusion") not in ("success", "failure"):
            continue
        if not r.get("started_at") or not r.get("completed_at"):
            continue
        output = r.get("output") or {}
        report = output.get("text") or ""
        # Stopped because the run reached its limit, with no failed test by then: the stage has no result.
        if r["conclusion"] == "failure" and RUN_LIMIT in report and not FAILED_TEST.search(report):
            continue
        end = _time(r["completed_at"])
        took = TOOK.search((r.get("output") or {}).get("title") or "")
        start = min(_time(r["started_at"]), end - int(took[1])) if took else _time(r["started_at"])
        if max(start, _time(FULL_SINCE)) < end:
            found[name] = (end, r["conclusion"] == "success")
    return found


def _git(*args: str, root: Path = sim_groups.ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], check=False, cwd=root, capture_output=True, text=True)


def fetch(commits: list[str], root: Path = sim_groups.ROOT) -> None:
    """Brings these commits, newest first and each the parent of the one before it, into the clone."""
    if not commits or all(_git("cat-file", "-e", f"{c}^{{commit}}", root=root).returncode == 0 for c in commits):
        return
    # Only a shallow clone takes a depth: it would cut the history of a full one.
    shallow = _git("rev-parse", "--is-shallow-repository", root=root).stdout.strip() == "true"
    depth = [f"--depth={len(commits)}"] if shallow else []
    retry = str(sim_groups.ROOT / "scripts" / "ci" / "git-fetch-retry.sh")
    subprocess.run(["sh", retry, "--quiet", "--no-tags", *depth, "origin", commits[0]], cwd=root, check=True)


def files_now(names: list[str]) -> Files:
    return {n: st.stage_tests(n) if n != "perf" else frozenset({n}) for n in names}


@functools.cache
def files_at(commit: str, root: Path = sim_groups.ROOT) -> Files:
    """The daily stages of `commit` and their test files."""
    with sim_groups.tree_at(commit, root) as tree:
        out = subprocess.run([sys.executable, "-c", LIST_STAGES], cwd=tree, check=True, capture_output=True, text=True)
    return {name: frozenset(files) for name, files in json.loads(out.stdout).items()} | {"perf": frozenset({"perf"})}


def results_of(ended: Ends, then: Files, now: Files) -> Ends:
    """The results of a commit whose stages had the files `then`, under the names that those files have `now`."""
    by_files = {files: ended[name] for name, files in then.items() if name in ended}
    return {name: by_files[files] for name, files in now.items() if files in by_files}


def read_history(
    commits: Iterable[str],
    files: Files,
    now: float,
    read: Callable[[str], Runs] = check_runs,
    then: Callable[[str], Files] = files_at,
) -> History:
    """The newest result of each daily stage, `files` being their test files now. `commits` is newest first."""
    commits = list(commits)
    history = History()
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(commits), 8):
            for sha, runs in zip(commits[i : i + 8], pool.map(read, commits[i : i + 8]), strict=True):
                ended = ended_stages(runs)
                listed = then(sha) if ended else {}
                if not any(name in ended for name in listed):
                    continue
                history.played.append(sha)
                for name, (end, passed) in results_of(ended, listed, files).items():
                    if name not in history.last:
                        history.last[name] = Result(now - end, passed, len(history.played) - 1)
            if len(history.last) == len(files) and len(history.played) >= 2:
                break
    return history


def must_tests(root: Path = sim_groups.ROOT) -> dict[str, set[str]]:
    """The test files that must run after a change of a source file."""
    found: dict[str, set[str]] = {}
    for line in (root / MUST_FILE).read_text().splitlines():
        source, *tests = line.split("#", 1)[0].split() or [""]
        if source:
            found.setdefault(source, set()).update(tests)
    return found


def touched(changed: list[str], names: list[str]) -> dict[str, int]:
    """How strongly each stage is touched by these changed files; a stage that is not touched is left out."""
    must = must_tests()
    weight = dict.fromkeys(st.own_and_importing_tests(changed), 1)
    for source in changed:
        for test in must.get(source, ()):
            weight[test] = MUST_WEIGHT
    found: dict[str, int] = {}
    for test, value in weight.items():
        stage = st.file_stage(test)
        if stage in names:
            found[stage] = found.get(stage, 0) + value
    return found


def recently_touched(
    history: History, names: list[str], head: str, changes: Callable[[str, str], list[str]]
) -> dict[str, int]:
    """The stages that a change touched since the last run, or since the run before it if they have not run since."""
    found: dict[str, int] = {}
    for number, base in enumerate(history.played[:2]):
        if base == head:
            continue
        for name, value in touched(changes(base, head), names).items():
            last = history.last.get(name)
            if last is None or last.run >= number:
                found[name] = max(found.get(name, 0), value)
    return found


def choose(history: History, touch: Mapping[str, int], plans: Mapping[str, tuple[int, float]]) -> list[str]:
    """The daily stages that this run plays, the most important first."""
    changed = sorted(touch, key=lambda n: (-touch[n], n))
    red = [n for n in plans if n in history.last and not history.last[n].passed and n not in touch]
    red.sort(key=lambda n: -history.last[n].age)
    old = [n for n in plans if n not in history.last or history.last[n].age > DUE_AGE_S]
    # Never played first, the longest of those at the front: a long one must not wait until a run has no time left.
    old.sort(key=lambda n: (1, -history.last[n].age) if n in history.last else (0, -plans[n][1]))
    part: dict[str, tuple[int, float]] = {}

    for name in [*old, *changed, *red]:
        # One stage always fits, however long it is.
        if name not in part and (not part or quick_plan.play({**part, name: plans[name]}) <= LONG_SECONDS):
            part[name] = plans[name]
    return list(part)


def main() -> None:
    if os.environ.get(SWITCH) != "1":
        return
    names = stages()
    part: list[str] = []
    known = True
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        now = time.time()
        commits = newest_commits(head, now)
        fetch(commits)
        history = read_history(commits, files_now(names), now)
        touch = recently_touched(history, names, head, changed_files)
        part = choose(history, touch, quick_plan.daily_stages(names))
        due = sum(n not in history.last or history.last[n].age > DUE_AGE_S for n in names)
        red = sum(not r.passed for r in history.last.values())
        why = f"{due} of {len(names)} have no result of the last 12 hours, {red} are red, a change touched {len(touch)}"
    except Exception as e:
        known = False
        why = f"no part, because their results are unknown: {type(e).__name__}: {e}"
    print(f"prepare: daily stages: {why}; this run plays {' '.join(part) or 'none'}", file=sys.stderr)
    if part and os.environ.get("CI_SHARED_DIR"):
        Path(os.environ["CI_SHARED_DIR"], "part-stages").write_text("\n".join(part) + "\n")
    for name in names:
        if name not in part:
            print(f"{name} {REASON}")
    if known and not part:
        print("daily no daily stage is due")


if __name__ == "__main__":
    main()
