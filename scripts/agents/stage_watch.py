"""Reports slow CI stages on master. It only reports: it never blocks, reverts, re-runs or labels a PR.

The scheduler calls `StageWatch.step` on every poll. The rules are in docs/dev/ci-guard.md:

- A stage's time is the `stage: <name>` check of a finished master push run (`sim passed in 286s`). Only
  passed stages count: a failed stage may have stopped early or at its hang limit.
- The recent time of a stage is the median of its last 5 passed times. Its baseline is the median of the
  passed times of the push runs that finished in the 7 days before, not counting those 5.
- A stage is slow when its recent median is over 300 s, or 20% or more over its baseline (a baseline needs
  3 runs).
- When any stage is slow, the watcher files one open `ci-health` issue, or comments on it when one is open.
  The text names each slow stage, its last 5 times against the baseline, and the slowest tests of the
  stage's pytest `--durations` output in the newest run.
- It acts once per newly finished push run, and logs one `stage_watch` line per step.
"""

from __future__ import annotations

import re
import statistics
from datetime import datetime, timedelta
from typing import Any, Callable, Protocol

PUSH_CHECK = "Tekton CI / insurgency-mapgen-push-"
STAGE_PREFIX = "stage: "
ISSUE_TITLE = "ci: master stage time is over the limit or growing"
LABELS = ["ci-health", "health", "status:todo", "area:build"]
RECENT_RUNS = 5
BASELINE_DAYS = 7
BASELINE_MIN_RUNS = 3
LIMIT_SECONDS = 300
GROWTH = 1.2
SLOWEST_TESTS = 5
STAGE_TIME_RE = re.compile(r"^(\S+) passed in (\d+)s$")
DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)s (?:call|setup|teardown)\s+(\S+::\S+)", re.MULTILINE)


class WatchGitHub(Protocol):
    def master_commits(self, count: int) -> list[str]: ...
    def commit_check_runs(self, sha: str) -> list[dict]: ...
    def file_or_update_issue(
        self, title: str, body: str, labels: list[str], milestone: str | None = None
    ) -> int | None: ...


def stage_times(runs: list[dict]) -> dict | None:
    """`{"at": finish time, "stages": {name: seconds}, "slowest": {name: [[seconds, test], ...]}}` of a
    master commit's newest finished push run, or None when it has no finished push run. A superseded run ends as
    skipped, so it has no stage times and is left out."""
    pushes = [
        r
        for r in runs
        if r.get("name") == PUSH_CHECK
        and r.get("status") == "completed"
        and (r.get("conclusion") or "").lower() in ("success", "failure")
    ]
    if not pushes:
        return None
    push = max(pushes, key=lambda r: r.get("id") or 0)
    stages: dict[str, int] = {}
    slowest: dict[str, list] = {}
    for r in sorted(runs, key=lambda r: r.get("id") or 0):
        name = r.get("name") or ""
        if not name.startswith(STAGE_PREFIX):
            continue
        out = r.get("output") or {}
        m = STAGE_TIME_RE.match(str(out.get("title") or ""))
        if not m or m.group(1) != name.removeprefix(STAGE_PREFIX):
            continue
        stages[m.group(1)] = int(m.group(2))
        found = [[float(sec), test] for sec, test in DURATION_RE.findall(str(out.get("text") or ""))]
        slowest[m.group(1)] = sorted(found, key=lambda t: (-t[0], t[1]))[:SLOWEST_TESTS]
    at = push.get("completed_at") or ""
    if not at:
        return None
    return {"at": at, "stages": stages, "slowest": slowest}


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def slow_stages(history: list[dict], now: datetime) -> list[dict]:
    """The slow stages. `history` is `stage_times` results, newest first."""
    out = []
    since = now - timedelta(days=BASELINE_DAYS)
    names = sorted({n for h in history[:RECENT_RUNS] for n in h["stages"]})
    for name in names:
        recent = [h["stages"][name] for h in history if name in h["stages"]][:RECENT_RUNS]
        if len(recent) < RECENT_RUNS:
            continue
        older = [
            h["stages"][name]
            for h in history[RECENT_RUNS:]
            if name in h["stages"] and datetime.fromisoformat(h["at"].replace("Z", "+00:00")) >= since
        ]
        recent_median = median(recent)
        baseline = median(older) if len(older) >= BASELINE_MIN_RUNS else None
        over_limit = recent_median > LIMIT_SECONDS
        grown = baseline is not None and recent_median >= baseline * GROWTH
        if over_limit or grown:
            out.append(
                {
                    "stage": name,
                    "recent": recent,
                    "median": recent_median,
                    "baseline": baseline,
                    "why": "over limit" if over_limit else "grown",
                }
            )
    return out


def issue_body(slow: list[dict], latest: dict) -> str:
    lines = [
        "Master's stage times, from the `stage: <name>` checks of the finished push runs (newest first). "
        "This is a report only: nothing is blocked.",
        "",
    ]
    for s in slow:
        base = "no baseline yet" if s["baseline"] is None else f"{s['baseline']:g} s"
        why = (
            f"over {LIMIT_SECONDS} s" if s["median"] > LIMIT_SECONDS else f"{GROWTH - 1:.0%} or more over its baseline"
        )
        times = ", ".join(f"{t} s" for t in s["recent"])
        lines += [
            f"## Stage `{s['stage']}`: median {s['median']:g} s ({why})",
            f"- last {RECENT_RUNS} runs: {times}",
            f"- 7-day baseline median: {base}",
        ]
        tests = latest["slowest"].get(s["stage"]) or []
        if tests:
            lines.append("- slowest tests in the newest run:")
            lines += [f"  - {sec:g} s `{test}`" for sec, test in tests]
        lines.append("")
    return "\n".join(lines)


class StageWatch:
    """One step per scheduler poll. `state` is the watcher's part of the scheduler state."""

    def __init__(
        self,
        gh: WatchGitHub,
        state: dict,
        cfg: dict,
        log: Callable[..., Any],
        milestone: Callable[[], tuple[str | None, int | None]],
        now: Callable[[], datetime],
        dry_run: bool = False,
    ):
        self.gh, self.state, self.cfg, self.log, self.milestone, self.now = gh, state, cfg, log, milestone, now
        self.dry_run = dry_run
        self.state.setdefault("runs", {})

    def decide(self, decision: str) -> None:
        self.log("stage_watch", decision=decision, line=decision, dry_run=self.dry_run)

    def history(self, commits: list[str]) -> list[dict]:
        """Stage times of the finished push runs of `commits` (newest first). Finished runs never change, so
        each commit is read once; unfinished and cancelled runs are read again next time."""
        cache = self.state["runs"]
        fetched = 0
        out: list[dict] = []
        for sha in commits:
            if sha not in cache:
                if fetched >= self.cfg.get("fetch_per_step", 30):
                    break
                fetched += 1
                times = stage_times(self.gh.commit_check_runs(sha))
                if times is None:
                    continue
                cache[sha] = times
            out.append({"sha": sha, **cache[sha]})
        for sha in [s for s in cache if s not in commits]:
            del cache[sha]
        return out

    def step(self) -> None:
        history = self.history(self.gh.master_commits(self.cfg.get("commits", 100)))
        if len(history) < RECENT_RUNS:
            self.decide(f"no action: {len(history)} finished master runs, need {RECENT_RUNS}")
            return
        latest = history[0]
        if self.state.get("reported") == latest["sha"]:
            self.decide(f"no action: {latest['sha'][:10]} already checked")
            return
        slow = slow_stages(history, self.now())
        if not slow:
            self.state["reported"] = latest["sha"]
            self.decide(f"no action: no slow stage at {latest['sha'][:10]}")
            return
        names = ", ".join(s["stage"] for s in slow)
        self.decide(f"slow stage {names} at {latest['sha'][:10]}: report")
        title, phase = self.milestone()
        labels = LABELS + ([f"phase:{phase}"] if phase else [])
        if not self.dry_run:
            self.gh.file_or_update_issue(ISSUE_TITLE, issue_body(slow, latest), labels, title)
        self.state["reported"] = latest["sha"]
