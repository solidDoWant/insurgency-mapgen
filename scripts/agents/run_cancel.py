"""Cancels superseded master push runs that wait or hang. The rules are in docs/dev/ci-guard.md:

- A master push run is superseded when a newer master commit has a push run of its own.
- A superseded run that has not started is cancelled: its push check run is `queued`, or `in_progress` with no
  `stage: ` check run on its commit. Pipelines-as-Code shows `in_progress` from the moment the PipelineRun exists,
  and each stage posts its check run as it ends, so a run with no stage check run either waits for a node or
  started a few minutes ago. Only one master run runs at a time, so of the superseded `in_progress` runs with no
  stage check run the oldest is kept (it may be the one that runs), unless another superseded run has a stage
  check run (that one runs). A superseded run whose pod starts skips every stage, so cancelling it loses nothing.
- A superseded run that has started is cancelled only when a stage has run longer than STAGE_LIMIT_S plus
  HANG_MARGIN_S. A long run whose stages are all within that time is left alone.
- The run of the newest commit that has a push run is never cancelled.

It cancels with a `/cancel insurgency-mapgen-push- branch:master` comment on the run's commit (Pipelines-as-Code,
the same way `/retest` works), and logs `cancelled <run>: superseded by <sha>, <reason>`. Pipelines-as-Code matches
the name in a `/cancel` comment against the run's `original-prname` annotation, the `generateName` in
`.tekton/push.yaml`, not against the generated name. It cancels only the runs on the commented commit.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Protocol

PUSH_CHECK = "Tekton CI / insurgency-mapgen-push-"
STAGE_PREFIX = "stage: "
# The push run's name in .tekton/push.yaml (its generateName), which a `/cancel` comment has to name.
PUSH_RUN_NAME = PUSH_CHECK.removeprefix("Tekton CI / ")

STAGE_LIMIT_S = 1800
HANG_MARGIN_S = 600


def cancel_comment() -> str:
    """The comment that cancels the master push run of the commit it is posted on."""
    return f"/cancel {PUSH_RUN_NAME} branch:master"


class CancelGitHub(Protocol):
    def master_commits(self, count: int) -> list[str]: ...
    def commit_check_runs(self, sha: str) -> list[dict]: ...
    def cancel_run(self, sha: str, run: str) -> None: ...


def _time(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


def run_name(check: dict) -> str:
    url = check.get("details_url") or ""
    return url.rstrip("/").rsplit("/", 1)[-1] if "/pipelineruns/" in url else str(check.get("id"))


def hung_stage(runs: list[dict], now: datetime) -> str | None:
    """The first running stage (by name) that has run past the limit plus the margin, with its time."""
    found = []
    for r in runs:
        name = r.get("name") or ""
        started = _time(r.get("started_at"))
        if name.startswith(STAGE_PREFIX) and r.get("status") == "in_progress" and started:
            seconds = (now - started).total_seconds()
            if seconds > STAGE_LIMIT_S + HANG_MARGIN_S:
                found.append((name.removeprefix(STAGE_PREFIX), int(seconds)))
    return f"{min(found)[0]} ran {min(found)[1]} s" if found else None


def to_cancel(commits: list[tuple[str, list[dict]]], now: datetime) -> list[dict]:
    """`commits` is `(sha, check runs)` of master's commits, newest first. Returns `{"sha", "run", "by",
    "reason"}` for each superseded push run that waits or hangs."""
    out = []
    newest: str | None = None
    # Superseded `in_progress` runs with no stage check run, oldest last; and whether a superseded run shows a stage.
    waiting: list[tuple[str, dict]] = []
    one_runs = False
    for sha, runs in commits:
        pushes = [r for r in runs if r.get("name") == PUSH_CHECK]
        if not pushes:
            continue
        if newest is None:
            newest = sha
            continue
        has_stage = any((r.get("name") or "").startswith(STAGE_PREFIX) for r in runs)
        for push in sorted(pushes, key=lambda r: r.get("id") or 0):
            status = push.get("status")
            if status not in ("queued", "in_progress"):
                continue
            if has_stage:
                one_runs = True
                if stage := hung_stage(runs, now):
                    out.append({"sha": sha, "run": run_name(push), "by": newest, "reason": f"stage hung: {stage}"})
            elif status == "queued":
                out.append({"sha": sha, "run": run_name(push), "by": newest, "reason": "not started"})
            else:
                waiting.append((sha, push))
    # The oldest waiting run may be the one that runs, before its first stage has ended.
    if waiting and not one_runs:
        waiting.pop()
    for sha, push in waiting:
        out.append({"sha": sha, "run": run_name(push), "by": newest or "", "reason": "not started"})
    return out


class RunCancel:
    """One step per scheduler poll. A run is asked to cancel once: `state` remembers it."""

    def __init__(
        self,
        gh: CancelGitHub,
        cfg: dict,
        state: dict,
        log: Callable[..., Any],
        now: Callable[[], datetime],
        dry_run: bool = False,
    ):
        self.gh, self.cfg, self.state, self.log, self.now = gh, cfg, state, log, now
        self.dry_run = dry_run

    def step(self) -> list[dict]:
        shas = self.gh.master_commits(self.cfg.get("commits", 10))
        found = to_cancel([(sha, self.gh.commit_check_runs(sha)) for sha in shas], self.now())
        done = self.state.setdefault("cancelled", [])
        found = [c for c in found if c["run"] not in done]
        for c in found:
            line = f"cancelled {c['run']}: superseded by {c['by'][:10]}, {c['reason']}"
            self.log("run_cancel", line=line, dry_run=self.dry_run)
            if not self.dry_run:
                self.gh.cancel_run(c["sha"], c["run"])
                done.append(c["run"])
        del done[:-50]
        return found
