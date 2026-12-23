"""Reports slow CI stages on master. It only reports: it never blocks, reverts, re-runs or labels a PR.

The scheduler calls `StageWatch.step` on every poll. The rules are in docs/dev/ci-guard.md:

- A stage's time is the `stage: <name>` check of a finished master push run (`sim passed in 286s`). Only
  passed stages count: a failed stage may have stopped early or at its hang limit. The seconds a stage waited at
  the memory gate for the other stages (`queued <s> s` in its `::: stage-table:` line) are taken off. A stage that can wait there for long and
  whose check does not show that line is left out: its time says how full the pod was, not how slow it is.
- The recent time of a stage is the median of its last 5 passed times. Its baseline is the median of the
  passed times of the push runs that finished in the 7 days before, not counting those 5.
- A stage is slow when its recent median is over 300 s, or 20% or more over its baseline (a baseline needs
  3 runs). A simulator stage (`sim...`) runs only every 90 minutes and holds up to half an hour of tests, so
  its limit is 1500 s: near the 1800 s at which its hang guard stops it.
- When any stage is slow, the watcher files one open `ci-health` issue, or comments on it when one is open.
  The text names each slow stage, its last 5 times against the baseline, and the slowest tests of the
  stage's pytest `--durations` output in the newest run.
- A stage's peak memory is the `::: peak memory of <stage>: N MiB` line in its check text. A stage whose
  median peak of the last 5 runs is 20% or more over the median of its baseline runs is reported in the same
  `ci-health` issue as a slow stage, with its last 5 peaks.
- A master push run whose report shows `SidecarOOM` counts as a failure: the watcher files or comments once
  on a `ci-health` issue naming the commit and run, even when no test failed.
- It acts once per newly finished push run, and logs one `stage_watch` line per step.
- On every step it also counts the master push runs that wait (their check run is `queued`). When more
  than 2 wait, it files or comments once on a second `ci-health` issue, naming the waiting runs and the
  running one, and stays quiet until the count is back to 2 or fewer.
"""

from __future__ import annotations

import re
import statistics
from datetime import datetime, timedelta
from typing import Any, Callable, Protocol

PUSH_CHECK = "Tekton CI / insurgency-mapgen-push-"
STAGE_PREFIX = "stage: "
# They wait for the other stages of a push run and sum them up (scripts/ci/run-result.py), so their time says nothing.
SUM_STAGES = (STAGE_PREFIX + "quick", STAGE_PREFIX + "daily")
ISSUE_TITLE = "ci: master stage time is over the limit or growing"
QUEUE_ISSUE_TITLE = "ci: more than 2 master push runs wait to start"
MAX_WAITING = 2
LABELS = ["ci-health", "health", "status:todo", "area:build"]
RECENT_RUNS = 5
BASELINE_DAYS = 7
BASELINE_MIN_RUNS = 3
LIMIT_SECONDS = 300
SIM_LIMIT_SECONDS = 1500
GROWTH = 1.2
SLOWEST_TESTS = 5
OOM_ISSUE_TITLE = "ci: master push run killed by SidecarOOM"
PEAK_RE = re.compile(r"^::: peak memory of (\S+): (\d+) MiB\s*$", re.MULTILINE)
SELECTIVE_RE = re.compile(r"^::: fast-lane: selective", re.MULTILINE)
QUEUED_RE = re.compile(r"^::: stage-table: (\S+) wall .*\bqueued (\d+) s\s*$", re.MULTILINE)
STAGE_TIME_RE = re.compile(r"^(\S+) passed in (\d+)s$")
DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)s (?:call|setup|teardown)\s+(\S+::\S+)", re.MULTILINE)


class WatchGitHub(Protocol):
    def master_commits(self, count: int) -> list[str]: ...
    def commit_check_runs(self, sha: str) -> list[dict]: ...
    def file_or_update_issue(
        self, title: str, body: str, labels: list[str], milestone: str | None = None
    ) -> int | None: ...


def limit_of(stage: str) -> int:
    return SIM_LIMIT_SECONDS if stage.startswith("sim") else LIMIT_SECONDS


def queues(stage: str) -> bool:
    """Whether the stage waits at the memory gate on a master run; the others start at once or nearly so."""
    return stage.startswith("sim") or stage == "perf"


def finished_pushes(runs: list[dict]) -> list[dict]:
    return [
        r
        for r in runs
        if r.get("name") == PUSH_CHECK
        and r.get("status") == "completed"
        and (r.get("conclusion") or "").lower() in ("success", "failure")
    ]


def stage_times(runs: list[dict]) -> dict | None:
    """`{"at": finish time, "stages": {name: seconds}, "slowest": {name: [[seconds, test], ...]}}` of a
    master commit's newest finished push run, or None when it has no finished push run. A superseded run ends as
    skipped (its push check still succeeds), so it has no stage times and is left out."""
    pushes = finished_pushes(runs)
    if not pushes:
        return None
    push = max(pushes, key=lambda r: r.get("id") or 0)
    stages: dict[str, int] = {}
    slowest: dict[str, list] = {}
    peaks: dict[str, int] = {}
    selective: list[str] = []
    for r in sorted(runs, key=lambda r: r.get("id") or 0):
        name = r.get("name") or ""
        if not name.startswith(STAGE_PREFIX) or name in SUM_STAGES:
            continue
        out = r.get("output") or {}
        m = STAGE_TIME_RE.match(str(out.get("title") or ""))
        if not m or m.group(1) != name.removeprefix(STAGE_PREFIX):
            continue
        queued = [int(sec) for name, sec in QUEUED_RE.findall(str(out.get("text") or "")) if name == m.group(1)]
        if not queued and queues(m.group(1)):
            continue
        stages[m.group(1)] = max(0, int(m.group(2)) - (queued[-1] if queued else 0))
        if SELECTIVE_RE.search(str(out.get("text") or "")):
            selective.append(m.group(1))
        found = [[float(sec), test] for sec, test in DURATION_RE.findall(str(out.get("text") or ""))]
        slowest[m.group(1)] = sorted(found, key=lambda t: (-t[0], t[1]))[:SLOWEST_TESTS]
        peak = PEAK_RE.findall(str(out.get("text") or ""))
        if peak:
            peaks[m.group(1)] = int(peak[-1][1])
    at = push.get("completed_at") or ""
    if not at or not stages:
        return None
    return {"at": at, "stages": stages, "slowest": slowest, "peaks": peaks, "selective": sorted(selective)}


def sidecar_oom_runs(runs: list[dict]) -> list[str]:
    """The names of the finished master push runs of one commit whose report shows `SidecarOOM`."""
    found = []
    for r in finished_pushes(runs):
        out = r.get("output") or {}
        if "SidecarOOM" in f"{out.get('title') or ''}\n{out.get('text') or ''}{out.get('summary') or ''}":
            found.append(run_name(r))
    return found


def queued_runs(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """The master push check runs of one commit that wait and that run, as `{"run", "created"}`."""
    waiting, running = [], []
    for r in sorted(runs, key=lambda r: r.get("id") or 0):
        if r.get("name") != PUSH_CHECK:
            continue
        item = {"run": run_name(r), "created": r.get("started_at") or r.get("created_at") or "unknown"}
        if r.get("status") == "queued":
            waiting.append(item)
        elif r.get("status") == "in_progress":
            running.append(item)
    return waiting, running


def run_name(check: dict) -> str:
    match = re.search(r"/pipelineruns/([^/?#]+)", check.get("details_url") or "")
    return match.group(1) if match else str(check.get("id"))


def queue_body(waiting: list[dict], running: list[dict]) -> str:
    lines = [
        f"{len(waiting)} master push runs wait to start (more than {MAX_WAITING}). "
        "This is a report only: nothing is blocked or cancelled.",
        "",
        "Waiting runs (commit, run, time created):",
    ]
    lines += [f"- `{w['sha'][:10]}` `{w['run']}` created {w['created']}" for w in waiting]
    lines += ["", "Running master run:"]
    lines += [f"- `{r['sha'][:10]}` `{r['run']}` started {r['created']}" for r in running] or ["- none"]
    return "\n".join(lines)


def full_stages(h: dict, key: str = "stages") -> dict:
    """The per-stage values of one run, without the stages that ran only some of their tests (a selective
    run: its time says nothing about the full stage)."""
    skip = set(h.get("selective", []))
    return {n: v for n, v in h.get(key, {}).items() if n not in skip}


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def slow_stages(history: list[dict], now: datetime) -> list[dict]:
    """The slow stages. `history` is `stage_times` results, newest first. A stage of a selective run is left out:
    the times of a stage are compared full run with full run."""
    history = [{**h, "stages": full_stages(h)} for h in history]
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
        over_limit = recent_median > limit_of(name)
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


def peak_growth(history: list[dict], now: datetime) -> list[dict]:
    """The stages whose median peak memory of the last runs is GROWTH or more over its baseline.
    `history` is `stage_times` results, newest first. Stages of selective runs are left out."""
    history = [{**h, "peaks": full_stages(h, "peaks")} for h in history]
    out = []
    since = now - timedelta(days=BASELINE_DAYS)
    names = sorted({n for h in history[:RECENT_RUNS] for n in h.get("peaks", {})})
    for name in names:
        recent = [h["peaks"][name] for h in history if name in h.get("peaks", {})][:RECENT_RUNS]
        if len(recent) < RECENT_RUNS:
            continue
        older = [
            h["peaks"][name]
            for h in history[RECENT_RUNS:]
            if name in h.get("peaks", {}) and datetime.fromisoformat(h["at"].replace("Z", "+00:00")) >= since
        ]
        if len(older) < BASELINE_MIN_RUNS:
            continue
        recent_median, baseline = median(recent), median(older)
        if recent_median >= baseline * GROWTH:
            out.append({"stage": name, "recent": recent, "median": recent_median, "baseline": baseline})
    return out


def peak_lines(grown: list[dict]) -> list[str]:
    lines = []
    for g in grown:
        times = ", ".join(f"{p} MiB" for p in g["recent"])
        lines += [
            f"## Stage `{g['stage']}`: median peak memory {g['median']:g} MiB ({GROWTH - 1:.0%} or more over its baseline)",
            f"- last {RECENT_RUNS} runs: {times}",
            f"- 7-day baseline median: {g['baseline']:g} MiB",
            "",
        ]
    return lines


def issue_body(slow: list[dict], latest: dict, grown: list[dict] | None = None) -> str:
    lines = [
        "Master's stage times, from the `stage: <name>` checks of the finished push runs (newest first), without the time a stage waited for the others. "
        "This is a report only: nothing is blocked.",
        "",
    ]
    for s in slow:
        base = "no baseline yet" if s["baseline"] is None else f"{s['baseline']:g} s"
        why = (
            f"over {limit_of(s['stage'])} s"
            if s["median"] > limit_of(s["stage"])
            else f"{GROWTH - 1:.0%} or more over its baseline"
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
    lines += peak_lines(grown or [])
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
        self.state.pop("runs", None)  # times read before the queued seconds were taken off
        self.state.setdefault("run_times", {})

    def decide(self, decision: str) -> None:
        self.log("stage_watch", decision=decision, line=decision, dry_run=self.dry_run)

    def history(self, commits: list[str]) -> list[dict]:
        """Stage times of the finished push runs of `commits` (newest first). Finished runs never change, so
        each commit is read once; unfinished and cancelled runs are read again next time."""
        cache = self.state["run_times"]
        fetched = 0
        self.waiting: list[dict] = []
        self.running: list[dict] = []
        out: list[dict] = []
        for sha in commits:
            if sha not in cache:
                if fetched >= self.cfg.get("fetch_per_step", 30):
                    break
                fetched += 1
                runs = self.gh.commit_check_runs(sha)
                waiting, running = queued_runs(runs)
                self.waiting += [{"sha": sha, **w} for w in waiting]
                self.running += [{"sha": sha, **r} for r in running]
                oom = sidecar_oom_runs(runs)
                if oom:
                    self.state.setdefault("oom", {})[sha] = oom
                times = stage_times(runs)
                if times is None:
                    if not finished_pushes(runs):
                        continue
                    # Finished with no stage times (superseded): final, so remember it and read it no more.
                    times = {"at": "", "stages": {}, "slowest": {}, "peaks": {}}
                cache[sha] = times
            if cache[sha].get("stages"):
                out.append({"sha": sha, **cache[sha]})
        for sha in [s for s in cache if s not in commits]:
            del cache[sha]
        return out

    def check_oom(self) -> None:
        """Reports each master push run that SidecarOOM killed, once."""
        oom = self.state.setdefault("oom", {})
        done = self.state.setdefault("oom_reported", [])
        new = sorted(sha for sha in oom if sha not in done)
        if not new:
            return
        self.decide(f"SidecarOOM in {len(new)} master runs: report")
        title, phase = self.milestone()
        labels = LABELS + ([f"phase:{phase}"] if phase else [])
        body = "\n".join(
            ["The pod's dind sidecar ran out of memory in these master push runs. This is a report only.", ""]
            + [f"- `{sha[:10]}` `{run}`" for sha in new for run in oom[sha]]
        )
        if not self.dry_run:
            self.gh.file_or_update_issue(OOM_ISSUE_TITLE, body, labels, title)
        done += new

    def check_queue(self) -> None:
        """Reports once per pile-up when more than MAX_WAITING master push runs wait."""
        count = len(self.waiting)
        if count <= MAX_WAITING:
            self.state["queue_reported"] = False
            return
        if self.state.get("queue_reported"):
            self.decide(f"no action: {count} master runs wait, already reported")
            return
        self.decide(f"{count} master runs wait: report")
        title, phase = self.milestone()
        labels = LABELS + ([f"phase:{phase}"] if phase else [])
        if not self.dry_run:
            self.gh.file_or_update_issue(QUEUE_ISSUE_TITLE, queue_body(self.waiting, self.running), labels, title)
        self.state["queue_reported"] = True

    def step(self) -> None:
        history = self.history(self.gh.master_commits(self.cfg.get("commits", 100)))
        self.check_queue()
        self.check_oom()
        if len(history) < RECENT_RUNS:
            self.decide(f"no action: {len(history)} finished master runs, need {RECENT_RUNS}")
            return
        latest = history[0]
        if self.state.get("reported") == latest["sha"]:
            self.decide(f"no action: {latest['sha'][:10]} already checked")
            return
        slow = slow_stages(history, self.now())
        grown = peak_growth(history, self.now())
        if not slow and not grown:
            self.state["reported"] = latest["sha"]
            self.decide(f"no action: no slow stage at {latest['sha'][:10]}")
            return
        names = ", ".join(sorted({s["stage"] for s in slow} | {g["stage"] for g in grown}))
        self.decide(f"slow stage {names} at {latest['sha'][:10]}: report")
        title, phase = self.milestone()
        labels = LABELS + ([f"phase:{phase}"] if phase else [])
        if not self.dry_run:
            self.gh.file_or_update_issue(ISSUE_TITLE, issue_body(slow, latest, grown), labels, title)
        self.state["reported"] = latest["sha"]
