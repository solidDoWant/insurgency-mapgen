"""Keeps master green: reverts the merge that turned master's CI red, and retries a run that failed for
infrastructure reasons once.

The scheduler calls `MasterGuard.step` on every poll. The rules are in docs/dev/ci-guard.md:

- The newest finished push run of master decides, also when many newer commits have no finished run yet. A test failure (a failed stage names a failing test, or shows
  a pytest failure summary or a collection error, and was not stopped at its time limit) opens a revert PR for the first red merge commit, arms
  auto-merge on it (squash, like every change) and reopens the issue that merge closed.
- A revert needs a failing test tied to the merge: the merge changed a file the test depends on (its import
  closure, the data files that closure names, or `uv.lock`). Otherwise the guard logs `test failure not tied
  to` and files or updates one `flaky test: <node id>` bug issue per failing test.
- One revert at a time. When the revert's own master run fails a test too, the guard stops and files one
  `needs-human` issue with both runs. It stays stopped until the operator creates `.pm/GUARD_RESUME`.
- An infrastructure failure (SidecarOOM, an evicted, deleted or killed pod, an image pull error, a queue timeout, or
  failed stages that name no failing test and show no pytest summary, or were stopped at the time limit) is retried once; a second one on the same commit files or updates one `bug` issue. It never reverts.
- A push run skipped because a newer commit had already replaced it (`superseded:` in its report) counts as cancelled.
- A revert whose own run was superseded is judged by the oldest newer master commit whose run passed or failed a test: that commit contains the revert.
  The wait for the revert's run ends after `revert_wait_seconds` (6 hours) with a log line.
- A cancelled run with no failed stage is neither retried nor reverted. One whose finished stage failed a test counts as a
  test failure, and a cancelled commit whose merge changed a file a failing test depends on can be the revert.
- Every step logs one `master_guard` line with the newest push run and the decision, also when it does nothing.

The guard never pushes to master and never changes repository settings. With `dry_run` it logs what it would
do and writes nothing.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Iterator, Protocol

PUSH_CHECK = "Tekton CI / insurgency-mapgen-push-"
STAGE_PREFIX = "stage: "
# They sum up the other stages of a push run (scripts/ci/run-result.py), so they say nothing new.
SUM_STAGES = (STAGE_PREFIX + "quick", STAGE_PREFIX + "daily")

# Signs in a run's or a stage's report that the cluster, not the code, stopped it.
INFRA_MARKERS = (
    ("sidecaroom", "SidecarOOM"),
    ("oomkilled", "pod killed (OOM)"),
    ("evicted", "pod evicted"),
    ("pipelineruntimeout", "run stopped at the wall time"),
    ("imagepullbackoff", "image pull error"),
    ("errimagepull", "image pull error"),
    ("infra: build queued", "queue timeout"),
    ("queue timeout", "queue timeout"),
    # Pipelines-as-Code could not create the PipelineRun: its start and end times are equal, so this
    # must count before a report is read as a run that only started.
    ("pipelinerun start failure", "the run failed to start"),
)

# Kinds of a commit (see `classify`) whose run has no result to judge.
NO_RESULT = ("pending", "cancelled")

# The title of a stage check run whose pod was stopped while the stage ran, e.g. "sim-2 did not finish: the ci pod was
# deleted (...)". Only the start of a report counts: a test that prints this line does not make its stage look stopped.
# The conclusion of such a stage is `cancelled`, also when nobody cancelled the run: only the run's own conclusion
# (`failure` or `cancelled`) tells an evicted pod from a run that a newer push replaced.
POD_DELETED_RE = re.compile(r"\S+ did not finish: the \S+ pod was deleted")
POD_DELETED_REASON = "the ci pod was deleted while its stages ran"
# The start of the report of a failed run (not of a stage), as Pipelines-as-Code writes it.
FAILED_RUN_RE = re.compile(r"Failed\s+Tekton CI/")
# One failed row of the task table in the report of a run.
FAILED_TASK_RE = re.compile(r"<td>[^<]*\bFailed\b[^<]*</td>\s*<td>[^<]*</td>\s*<td>\s*\[([\w.-]+)\]\(")
# Tasks that no change can make fail: `clone` runs no code of the repository, and `run-gate` saves the gate's exit
# code for the next task instead of failing with it (.tekton/engine-check.yaml). When one fails, its pod was stopped.
POD_ONLY_TASKS = {"clone", "run-gate"}

FAILED = {"failure", "timed_out", "startup_failure", "action_required"}
CLOSING_RE = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)[ \t]*:?[ \t]+#(\d+)", re.I)
# A `FAILED` or `ERROR` line names a test node ID; a collection error (an ImportError in a test file) names only the file.
NODE_ID_RE = re.compile(r"(?:^|\s)(?:FAILED|ERROR) (\S+\.py(?:::\S+)?)(?=\s|$)")
# A pytest summary line with failures or errors, e.g. "====== 1 failed, 2294 passed in 155.68s ======".
PYTEST_FAIL_SUMMARY_RE = re.compile(r"^(?:=+ )?\d+ (?:failed|errors?)\b[^\n]* in [\d.]+s", re.M)
# The line a stage prints when its hang guard stopped it (ci.yaml). A pytest summary printed before the stop
# may count tests the stop itself interrupted, so such a stage is never a test failure.
# The run's own time limit prints `ci-stages: stopped after its limit: the run's time limit`, with no `stage`
# before `stopped`, and stops every stage still running or waiting to start.
TIME_LIMIT_RE = re.compile(r"\bstopped after its (?:hang guard|limit)\b|\b(?:hang guard|limit) of \d+ s\s*\Z")
# The line a stage prints when the stage, its container or the docker client was killed or crashed (a signal such
# as 9 or 11, exit 137 or 139). Such a stage did not stop at a time limit, even in a stopped run.
CRASH_RE = re.compile(r"ended with status 1[3-9]\d\b|killed or crashed")
# The line of a stage whose container reached its own memory limit, or lost a process at the cap of all stage
# containers together (scripts/ci/memory-gate.sh). The kill ends a pytest
# worker, and pytest then reports the test it ran as failed.
OWN_LIMIT_RE = re.compile(r"out of memory at (?:the stage's own limit|the cap of all stages together)")
# A report that ends inside a `FAILED` or `ERROR` line, before the test ID is complete.
CUT_FAILURE_RE = re.compile(r"(?:^|\s)(?:FAILED|ERROR) (\S*)\Z")
# A failed stage check run whose whole report is its title, e.g. "sim-5 failed in 1248s": the report task did not
# post the stage's output, so the guard has no test result to read.
TITLE_ONLY_RE = re.compile(r"(?:[\w.-]+ failed in \d+s\s*)+")
MISSING_REPORT_REASON = "stage report missing (no test result in the stage check run)"
MISSING_REPORT_NOTE = (
    "The failed stage check runs carry no report text, so the guard could not tell a test failure from a "
    "killed stage. The cause is the CI report task, which does not post the stage output; the fix is in the "
    "shared CI tools, not in this repository."
)
SLOW_STAGES_TITLE = "ci: master stages stopped at their time limit"
REVERT_WAIT_SECONDS = 6 * 3600
REVERT_BUG_TITLE = "ci: automatic revert of a red master commit failed"
INFRA_BUG_TITLE = "ci: infrastructure failure repeated on one commit"
FLAKY_TITLE = "flaky test: "


class GuardGitHub(Protocol):
    def master_commits(self, count: int) -> list[str]: ...
    def commit_check_runs(self, sha: str) -> list[dict]: ...
    def commit_prs(self, sha: str) -> list[dict]: ...
    def commit_changes(self, sha: str) -> tuple[str | None, list[str]]: ...
    def test_inputs(self, sha: str, tests: list[str]) -> dict[str, list[str]]: ...
    def pr_merge_commit(self, pr: int) -> tuple[str, str | None]: ...
    def open_revert_pr(self, sha: str, title: str, body: str) -> tuple[int, str]: ...
    def arm_auto_merge(self, pr: int, sha: str) -> None: ...
    def reopen_issue(self, issue: int, body: str) -> None: ...
    def set_status(self, issue: int, status: str, remove: list) -> None: ...
    def retest_commit(self, sha: str) -> None: ...
    def file_or_update_issue(self, title: str, body: str, labels: list[str]) -> int | None: ...
    def report_ci_health(self, title: str, body: str) -> None: ...


def run_name(check: dict) -> str:
    match = re.search(r"/pipelineruns/([^/?#]+)", check.get("details_url") or "")
    return match.group(1) if match else str(check.get("id"))


def report_text(check: dict) -> str:
    out = check.get("output") or {}
    return "\n".join(str(out[k]) for k in ("title", "summary", "text") if out.get(k))


def is_superseded(check: dict) -> bool:
    """True when a skipped check run's report says the run ended because a newer commit became master's head."""
    return (check.get("conclusion") or "").lower() == "skipped" and "superseded:" in report_text(check).lower()


def all_stages_superseded(latest: dict[str, dict]) -> bool:
    """True when no stage of the run ran: every stage check run was skipped as superseded, or there are none.

    The push check run of a superseded run ends as `success`, not `skipped`, so the stages decide. A run that
    posts no stage check run at all and still ends `success` skipped every stage too (its report task was
    skipped, so nothing says why). A failed push check run with no stage check runs is an infrastructure failure."""
    # The cleanup of the disk plays in every run.
    stages = [r for name, r in latest.items() if name.startswith(STAGE_PREFIX) and name != f"{STAGE_PREFIX}cleanup"]
    if not stages:
        push = latest.get(PUSH_CHECK)
        return bool(push) and (push.get("conclusion") or "").lower() == "success"
    return all(is_superseded(r) for r in stages)


def infra_reason(text: str) -> str | None:
    """The infrastructure failure a report shows, or None."""
    if POD_DELETED_RE.match(text):
        return POD_DELETED_REASON
    low = text.lower()
    reason = next((reason for marker, reason in INFRA_MARKERS if marker in low), None)
    if reason or not FAILED_RUN_RE.match(text):
        return reason
    task = next((t for t in FAILED_TASK_RE.findall(text) if t in POD_ONLY_TASKS), None)
    return f"the pod of the {task} task was stopped" if task else None


def failing_tests(text: str) -> list[str]:
    """The pytest node IDs of the `FAILED` and `ERROR` lines in a report, in order, once each."""
    return list(dict.fromkeys(NODE_ID_RE.findall(text)))


def has_cut_failure_line(text: str) -> bool:
    """True when a report ends inside a `FAILED` or `ERROR` line, so its test ID was cut off.

    CI cuts a stage report to fit the size limit of a task result; the test IDs of the failing tests are then
    cut too (`FAILED tes`). The line still shows that pytest failed a test, but not which."""
    match = CUT_FAILURE_RE.search(text)
    if not match:
        return False
    token = match.group(1)
    return "tests/".startswith(token) or token.startswith("tests/")


def has_test_result(text: str) -> bool:
    """True when a stage report shows pytest ran and failed: a named failing test, a collection error, a failure summary line or a failure line cut off at the end."""
    return bool(failing_tests(text) or PYTEST_FAIL_SUMMARY_RE.search(text) or has_cut_failure_line(text))


def latest_by_name(runs: list[dict]) -> dict[str, dict]:
    """The newest check run of each name (a retried run adds check runs with the same names), without SUM_STAGES."""
    out: dict[str, dict] = {}
    for run in sorted(runs, key=lambda r: r.get("id") or 0):
        if run["name"] not in SUM_STAGES:
            out[run["name"]] = run
    return out


def looks_unfinished(push: dict) -> bool:
    """True when a push check run that reports a failure is really a run that only started.

    Pipelines-as-Code can post a `failure` conclusion with the title "CI has Started" and the summary "is
    running" while the PipelineRun still runs. Its start and end times are then equal."""
    low = report_text(push).lower()
    if "is running" in low or "ci has started" in low:
        return True
    return bool(push.get("started_at")) and push.get("started_at") == push.get("completed_at")


SELECTIVE_MARK = "::: fast-lane: selective"


def is_selective(runs: list[dict]) -> bool:
    """True when a stage of the run (or the run) ran only the tests that a change can reach.

    A stage prints `::: fast-lane: selective since <sha>` at its end then. A report without the line is a full
    run, so a master run from before selective runs counts as full. A green selective run proves only the
    tests it selected, so it neither ends a row of red commits nor shows a failure fixed."""
    return any(SELECTIVE_MARK in report_text(r) for r in latest_by_name(runs).values())


def classify(runs: list[dict]) -> dict:
    """What master's push run on one commit says: {"kind", ...}.

    A failed stage with no pytest failure summary and no named failing test is an infrastructure failure. A stage
    stopped at its time limit, or in a run stopped at its time limit, never counts as a test failure,
    even when it names one; a run whose failed stages were all stopped that way is "slow", not a failure of the code.
    Stages that fail together with a test result are test failures.

    kind is "pending" (no finished push run, or a failure report of a run that has only started), "success", "cancelled", "infra" (with "reason"), "slow" (with "stages": [{name, url}], the stopped or unstarted stages) or "test" (with
    "stages": [{name, url, tests}] and "cancelled": True when a newer push cancelled the run after a stage had
    failed a test). A cancelled run with no such stage is "cancelled". A failed run with no failed stage and no infrastructure sign stopped
    before any test ran, so it counts as an infrastructure failure."""
    latest = latest_by_name(runs)
    push = latest.get(PUSH_CHECK)
    if not push or push.get("status") != "completed":
        return {"kind": "pending"}
    base = {"run": run_name(push), "url": push.get("details_url") or ""}
    conclusion = (push.get("conclusion") or "").lower()
    if all_stages_superseded(latest) or (
        conclusion == "skipped" and any(is_superseded(r) for r in [push, *latest.values()])
    ):
        # A newer master commit took over before any stage ran: this run proves nothing about its commit.
        return {"kind": "cancelled", "superseded": True, **base}
    if conclusion in ("success", "neutral", "skipped"):
        return {"kind": "success", **base}
    cancelled = conclusion == "cancelled"
    stages = [
        r
        for name, r in sorted(latest.items())
        if name.startswith(STAGE_PREFIX) and (r.get("conclusion") or "").lower() in FAILED
    ]
    reason = infra_reason(report_text(push)) or next(
        (infra_reason(report_text(r)) for r in stages if infra_reason(report_text(r))), None
    )
    if cancelled:
        # A newer push cancelled the run, but a stage that finished before then still counts when it failed a test.
        reason = None
    if reason:
        return {"kind": "infra", "reason": reason, **base}
    if not stages and not cancelled and looks_unfinished(push):
        # The run is still going: look again on a later poll.
        return {"kind": "pending"}
    if not stages and not cancelled:
        deleted = any(POD_DELETED_RE.match(report_text(r)) for r in latest.values() if run_name(r) == run_name(push))
        reason = POD_DELETED_REASON if deleted else "the run failed before any stage reported"
        return {"kind": "infra", "reason": reason, **base}

    # A stage counts as a test failure when its report names a failing test, or shows a pytest failure summary
    # and was not stopped at its time limit. It does not matter that other stages failed at the same time: an
    # import error fails many stages within seconds. A stage killed without a result says nothing about the code.
    # A stage is stopped only when its own report has a stop line: ci-stages writes one into every stage the run's
    # time limit cuts, and a stage's hang guard prints its own.
    def time_stopped(r: dict) -> bool:
        return bool(TIME_LIMIT_RE.search(report_text(r)))

    def memory_killed(r: dict) -> bool:
        return bool(OWN_LIMIT_RE.search(report_text(r)))

    failed_stages = stages
    stages = [r for r in stages if has_test_result(report_text(r)) and not time_stopped(r) and not memory_killed(r)]
    if not stages:
        if cancelled:
            return {"kind": "cancelled", **base}
        if any(CRASH_RE.search(report_text(r)) and not TIME_LIMIT_RE.search(report_text(r)) for r in failed_stages):
            return {"kind": "infra", "reason": "a stage was killed or crashed", **base}
        stopped = [r for r in failed_stages if time_stopped(r)]
        # A failed stage that was not stopped and shows no test result (lint) is not slow: retry the run.
        if stopped and all(time_stopped(r) or has_test_result(report_text(r)) for r in failed_stages):
            return {
                "kind": "slow",
                **base,
                "stages": [
                    {
                        "name": r["name"].removeprefix(STAGE_PREFIX),
                        "url": r.get("details_url") or base["url"],
                        "tests": failing_tests(report_text(r)),
                    }
                    for r in stopped
                ],
            }
        if any(TITLE_ONLY_RE.fullmatch(report_text(r).strip().replace("\n", " ")) for r in failed_stages):
            return {"kind": "infra", "reason": MISSING_REPORT_REASON, **base}
        return {"kind": "infra", "reason": "failed stages show no test result (killed or stopped)", **base}
    return {
        "kind": "test",
        **base,
        "cancelled": cancelled,
        "stages": [
            {
                "name": r["name"].removeprefix(STAGE_PREFIX),
                "url": r.get("details_url") or base["url"],
                "tests": failing_tests(report_text(r)),
            }
            for r in stages
        ],
    }


def passed_once(runs: list[dict]) -> bool:
    """True when any push run of the commit finished green with its stages run (not superseded).

    A retest or a later superseded run can replace the newest push check run of a commit that already passed;
    the commit is not a culprit then."""
    return any(
        r.get("name") == PUSH_CHECK
        and r.get("status") == "completed"
        and (r.get("conclusion") or "").lower() == "success"
        and not is_superseded(r)
        and not all_stages_superseded(latest_by_name([x for x in runs if run_name(x) == run_name(r)]))
        for r in runs
    )


def ran_green(runs: list[dict], stages: set[str]) -> bool:
    """True when every stage in `stages` (check run names) finished green in some run of the commit.

    Stage selection can leave a stage out of a master run altogether, with no check run and no selective
    line. Such a green run proves nothing about that stage, so it must not end a row of red commits."""
    return all(
        any(
            r.get("name") == name and (r.get("conclusion") or "").lower() == "success" and not is_superseded(r)
            for r in runs
        )
        for name in stages
    )


def infra_runs(runs: list[dict]) -> list[str]:
    """The names of the push runs on one commit that failed for infrastructure reasons, oldest first."""
    found = []
    for push in sorted((r for r in runs if r["name"] == PUSH_CHECK), key=lambda r: r.get("id") or 0):
        if push.get("status") != "completed" or (push.get("conclusion") or "").lower() not in FAILED:
            continue
        verdict = classify([r for r in runs if r["name"] != PUSH_CHECK] + [push])
        if verdict["kind"] == "infra":
            found.append(run_name(push))
    return found


def test_file(node_id: str) -> str:
    return node_id.split("::", 1)[0]


def closed_issues(body: str) -> list[int]:
    return sorted({int(n) for n in CLOSING_RE.findall(body or "")})


def verdict_tests(verdict: dict) -> list[str]:
    """The sorted failing test ids a "test" verdict names, over all its stages."""
    return sorted({t for stage in verdict.get("stages", []) for t in stage["tests"]})


def failure_text(verdict: dict) -> str:
    lines = []
    for stage in verdict.get("stages", []):
        tests = ", ".join(f"`{t}`" for t in stage["tests"]) or "not named in the stage report; see the log"
        lines.append(f"- stage `{stage['name']}`: {tests} ([log]({stage['url']}))")
    lines.append(f"- run: [{verdict['run']}]({verdict['url']})")
    return "\n".join(lines)


class MasterGuard:
    """One step per scheduler poll. `state` is the guard's part of the scheduler state (kept across restarts)."""

    def __init__(
        self,
        gh: GuardGitHub,
        state: dict,
        cfg: dict,
        log: Callable[..., Any],
        dry_run: bool = False,
        clock: Callable[[], float] = time.time,
    ):
        self.gh, self.state, self.cfg, self.log, self.dry_run = gh, state, cfg, log, dry_run
        self.clock = clock
        for table in ("handled", "retried", "decided"):
            self.state.setdefault(table, {})
        self._inputs: dict[tuple[str, tuple[str, ...]], dict[str, list[str]]] = {}

    def act(self, what: str, fn: Callable[[], Any]) -> Any:
        self.log("master_guard", action=what, dry_run=self.dry_run)
        return None if self.dry_run else fn()

    def decide(self, run: str, decision: str) -> None:
        """Logs the one line a step owes: master's newest push run and what the guard decided."""
        self.log("master_guard", run=run, decision=decision, line=f"{run}: {decision}", dry_run=self.dry_run)

    def step(self) -> None:
        if self.state.get("stopped"):
            self.decide("-", "no action: the guard is stopped")
            return
        commits = self.gh.master_commits(self.cfg.get("commits", 10))
        verdicts: list[tuple[str, dict, list[dict]]] = []
        for sha in commits:
            runs = self.gh.commit_check_runs(sha)
            verdict = classify(runs)
            verdicts.append((sha, verdict, runs))
            if verdict["kind"] == "success" and is_selective(runs):
                continue  # it ran only some tests: a red run below it can still stand
            if verdict["kind"] not in NO_RESULT:
                break
        if not verdicts:
            self.decide("-", "no action: no commits")
            return
        if all(verdict["kind"] in NO_RESULT for _, verdict, _ in verdicts):
            # More merges than the window holds landed while the newest finished run was going. The commits read
            # here join the window: the searches for a fix must see every commit above the failed one.
            for sha in self.below(commits):
                commits = [*commits, sha]
                runs = self.gh.commit_check_runs(sha)
                verdict = classify(runs)
                verdicts.append((sha, verdict, runs))
                if verdict["kind"] not in NO_RESULT:
                    break
        sha, verdict, runs = verdicts[-1]
        name = verdict.get("run") or f"{sha[:10]} ({verdict['kind']})"
        if self.state.get("revert"):
            self.follow_revert(commits)
            if self.state.get("stopped") or self.state.get("revert"):
                self.decide(name, "no action: waiting for the revert")
                return
        if verdict["kind"] == "infra":
            self.retry(sha, verdict, runs, head=commits[0])
        elif verdict["kind"] == "slow":
            self.report_slow(sha, verdict)
        elif verdict["kind"] == "test" and (fixed := self.fixed_on_newer(commits, sha, verdict)):
            self.decide(name, f"no action: fixed on a newer commit {fixed[:10]}")
        elif verdict["kind"] == "test":
            culprit, passed_over, infra_over = self.first_red(commits, sha, verdict)
            if verdict["run"] in self.state["decided"]:
                self.decide(name, f"already decided for this run ({self.state['decided'][verdict['run']][:10]})")
            elif culprit in self.state["handled"] or any(
                r.get("reverted_sha") == culprit for r in self.state.get("history", [])
            ):
                self.decide(name, f"already handled, reverted {culprit[:10]}")
            elif not self.tied_to(culprit, verdict):
                self.decide(
                    name,
                    f"test failure not tied to {culprit[:10]}, no revert"
                    + self.cancelled_note(passed_over)
                    + self.infra_note(infra_over),
                )
                self.report_flaky(sha, verdict)
                self.state["handled"][culprit] = "not-tied"
            elif waiting := self.pending_fix(commits, sha, verdict):
                self.decide(name, f"no action: waiting for {waiting[:10]}, which changes the failing test's inputs")
            else:
                self.decide(name, f"test failure, revert {culprit[:10]}")
                self.revert(culprit, verdict)
        else:
            self.decide(name, f"no action: {verdict['kind']}")

    def below(self, commits: list[str]) -> list[str]:
        """The commits below the window `commits`, newest first, up to `history_commits` of master's history.

        They are found by the window's last commit, because a merge can land between the two reads."""
        longer = self.gh.master_commits(self.cfg.get("history_commits", 100))
        return longer[longer.index(commits[-1]) + 1 :] if commits[-1] in longer else []

    def fixed_on_newer(self, commits: list[str], sha: str, verdict: dict) -> str | None:
        """The newest commit above `sha` whose push run shows the failing tests fixed, or None.

        A newer commit fixes them when its run succeeded, or when every stage that failed on `sha` has either
        passed there (its push check can still be running) or failed there on named tests that are none of the
        tests that failed on `sha`. Other failures on the newer run are that commit's own to handle. Pending,
        cancelled, superseded and unnamed failures prove nothing."""
        failed = {STAGE_PREFIX + stage["name"]: set(stage["tests"]) for stage in verdict["stages"]}
        for newer in commits[: commits.index(sha)]:
            runs = self.gh.commit_check_runs(newer)
            if is_selective(runs):
                continue
            newer_verdict = classify(runs)
            if newer_verdict["kind"] == "success":
                return newer
            latest = latest_by_name(runs)
            stages = {n: r for n, r in latest.items() if n.startswith(STAGE_PREFIX)}
            now_failing = {
                STAGE_PREFIX + stage["name"]: set(stage["tests"])
                for stage in (newer_verdict["stages"] if newer_verdict["kind"] == "test" else [])
            }

            def cleared(name: str) -> bool:
                if (stages[name].get("conclusion") or "").lower() == "success":
                    return True
                tests = now_failing.get(name)
                return bool(tests) and bool(failed[name]) and not tests & failed[name]

            if (
                failed
                and failed.keys() <= stages.keys()
                and not all_stages_superseded(latest)
                and all(cleared(n) for n in failed)
            ):
                return newer
        return None

    def pending_fix(self, commits: list[str], sha: str, verdict: dict) -> str | None:
        """The oldest commit above `sha` whose run is still pending and whose merge changed an input of a
        failing test (see `tied_tests`), or None. Its run may show the failure fixed, so the guard decides again
        when that run has finished. A cancelled or superseded run is finished and does not count."""
        for newer in reversed(commits[: commits.index(sha)]):
            if classify(self.gh.commit_check_runs(newer))["kind"] == "pending" and self.tied_tests(newer, verdict):
                return newer
        return None

    def tied_to(self, sha: str, verdict: dict, strict: bool = False) -> bool:
        """True when a failing test is tied to the merge `sha` (see `tied_tests`). A stage that names no test
        cannot be checked and counts as tied, unless `strict` (a cancelled commit, which shows no failure of
        its own): then a named test must be tied."""
        if any(not stage["tests"] for stage in verdict["stages"]):
            return not strict
        return bool(self.tied_tests(sha, verdict))

    def tied_tests(self, sha: str, verdict: dict) -> list[str]:
        """The named failing tests whose result the merge `sha` can change: it changed a file in the test file's
        import closure, a data file that closure names, or the lock file (the test-result cache's inputs),
        on the merge commit or on its parent (a merge that deletes an imported module). A pass on the parent's
        run proves nothing: a flaky test passes on some parent."""
        named = sorted({t for stage in verdict["stages"] for t in stage["tests"]})
        parent, changed = self.gh.commit_changes(sha)
        files = sorted({test_file(t) for t in named})
        reach: dict[str, set[str]] = {f: {f} for f in files}
        for commit in [sha, parent] if parent else [sha]:
            for file, deps in self.test_inputs(commit, files).items():
                reach.setdefault(file, {file}).update(deps)
        return [t for t in named if reach[test_file(t)] & set(changed)]

    def test_inputs(self, sha: str, files: list[str]) -> dict[str, list[str]]:
        key = (sha, tuple(files))
        if key not in self._inputs:
            self._inputs[key] = self.gh.test_inputs(sha, files)
        return self._inputs[key]

    def report_flaky(self, sha: str, verdict: dict) -> None:
        """Files one `bug` issue per failing test that no merge is tied to, or comments on its open issue."""
        for stage in verdict["stages"]:
            for test in stage["tests"]:
                body = (
                    f"`{test}` failed on master, but the merge it failed after changed no file the test depends "
                    f"on, so nothing was reverted.\n\n- commit: {sha[:10]}\n- stage: `{stage['name']}` "
                    f"([log]({stage['url']}))\n- run: [{verdict['run']}]({verdict['url']})"
                )
                self.act(
                    f"file or update the flaky-test issue for {test}",
                    lambda title=FLAKY_TITLE + test, body=body: self.gh.file_or_update_issue(title, body, ["bug"]),
                )

    @staticmethod
    def cancelled_note(cancelled: list[str]) -> str:
        return f" (cancelled commits: {', '.join(c[:10] for c in cancelled)})" if cancelled else ""

    @staticmethod
    def infra_note(infra: list[str]) -> str:
        return f" (infrastructure-failed commits: {', '.join(c[:10] for c in infra)})" if infra else ""

    def older_commits(self, commits: list[str], newest_red: str) -> Iterator[str]:
        """The commits below `newest_red`, newest first. When the window ends, read further back (up to
        `history_commits`), because one master run can cover more merges than the window holds."""
        yield from commits[commits.index(newest_red) + 1 :]
        longer = self.gh.master_commits(self.cfg.get("history_commits", 100))
        if newest_red in longer:
            yield from longer[max(longer.index(newest_red) + 1, len(commits)) :]

    def first_red(self, commits: list[str], newest_red: str, verdict: dict) -> tuple[str, list[str], list[str]]:
        """The merge that broke master, and the commits passed over because their run was cancelled.

        The row of red commits ends at `newest_red`; a green full run that ran the failing stages ends it. A green
        selective run does not end it: it ran only some tests. Nor does a green run that left a failing stage out. Pending commits are passed over. The culprit is the oldest commit of the row that failed a test, or whose cancelled or
        selective run hides a failure, or whose run died of infrastructure before any test ran: such a commit
        counts only when its merge changed a file a failing test depends on."""
        failed = {STAGE_PREFIX + stage["name"] for stage in verdict["stages"]}
        row: list[tuple[str, dict]] = [(newest_red, verdict)]
        for sha in self.older_commits(commits, newest_red):
            older_runs = self.gh.commit_check_runs(sha)
            older = classify(older_runs)
            if older["kind"] == "success" or passed_once(older_runs):
                older = {"kind": "selective"}
                if not is_selective(older_runs) and ran_green(older_runs, failed):
                    break  # a full run proves its whole history
                if ran_green(older_runs, failed):
                    # A selective run covers every merge since its base for the tests those merges reach, so
                    # each tied merge below it passed. Its own merge stays a candidate.
                    row.append((sha, older))
                    break
            row.append((sha, older))
        cancelled = [sha for sha, v in row if v["kind"] == "cancelled"]
        infra = [sha for sha, v in row if v["kind"] == "infra"]
        culprit = newest_red
        # The failing run's own commit comes first: a superseded commit before it is a candidate only when the
        # merge of the run's own commit changed no input of a failing test.
        head_tied = self.tied_to(newest_red, verdict)
        for sha, v in reversed(row):  # oldest first
            if v.get("superseded") and head_tied:
                continue
            hidden = v["kind"] in ("cancelled", "infra", "selective", "slow")
            if v["kind"] == "test" or (hidden and self.tied_to(sha, verdict, strict=True)):
                culprit = sha
                break
        return culprit, cancelled, infra

    def retry(self, sha: str, verdict: dict, runs: list[dict], head: str | None = None) -> None:
        failed = infra_runs(runs)
        done = self.state["retried"].get(sha, [])
        run = verdict["run"]
        if head is not None and sha != head:
            self.decide(run, "no action: newer head")
            return
        if run in done or self.state["handled"].get(sha) == "infra-bug":
            self.decide(run, "already handled")
            return
        # A retest can replace the commit's push check run, so `failed` alone can show one run forever.
        failed = sorted({*failed, *done, run})
        if len(failed) < 2:
            self.decide(run, "infrastructure, retry once")
            self.log("master_guard_retry", line=f"retrying {run}: {verdict['reason']}")
            self.act(f"/retest branch:master on {sha[:10]}", lambda: self.gh.retest_commit(sha))
            self.state["retried"][sha] = done + [run]
            return
        self.decide(run, "infrastructure twice, file the bug issue")
        body = (
            f"Master's push run failed twice on {sha[:10]} for infrastructure reasons ({verdict['reason']}), "
            f"so it is not retried again and not reverted.\n\n" + "\n".join(f"- run `{name}`" for name in failed)
        )
        if verdict["reason"] == MISSING_REPORT_REASON:
            body += "\n\n" + MISSING_REPORT_NOTE
        self.act(
            f"file or update the bug issue for {sha[:10]}",
            lambda: self.gh.file_or_update_issue(INFRA_BUG_TITLE, body, ["bug", "ci-health"]),
        )
        self.state["handled"][sha] = "infra-bug"

    def report_slow(self, sha: str, verdict: dict) -> None:
        """Names the stages a time limit stopped on the open `ci-health` issue, once per run.

        The run says nothing about the code, so nothing is reverted, bisected or retested (a retest of a run
        that is too slow would stop at the same limit)."""
        run = verdict["run"]
        if run in self.state["handled"]:
            self.decide(run, "already reported, stages stopped at their time limit")
            return
        self.decide(run, "stages stopped at their time limit, report to ci-health, no revert")
        stages = "\n".join(
            f"- stage `{s['name']}` ([log]({s['url']}))"
            + (f", tests it names: {', '.join(f'`{t}`' for t in s['tests'])}" if s.get("tests") else "")
            for s in verdict["stages"]
        )
        body = (
            f"Master's push run [{run}]({verdict['url']}) on {sha[:10]} failed only on time: a time limit stopped "
            f"or never started these stages, and no test failed.\n\n{stages}"
        )
        self.act("comment on the ci-health issue", lambda: self.gh.report_ci_health(SLOW_STAGES_TITLE, body))
        if not self.dry_run:
            self.state["handled"][run] = "slow"

    def revert(self, sha: str, verdict: dict) -> None:
        if sha in self.state["handled"]:
            return
        if any(r.get("reverted_sha") == sha for r in self.state.get("history", [])):
            return
        prs = self.gh.commit_prs(sha)
        merged = prs[0] if prs else {}
        issues = closed_issues(merged.get("body") or "")
        failure = failure_text(verdict)
        title = f"revert: {(merged.get('title') or sha[:10])[:200]}"
        body = (
            f"Master's push run failed a test after {sha[:10]}"
            + (f" (PR #{merged['number']})" if merged.get("number") else "")
            + ". This reverts it.\n\n"
            + failure
            + "".join(f"\n\nRefs #{n}" for n in issues)
        )
        try:
            opened = self.act(f"open a revert PR for {sha[:10]}", lambda: self.gh.open_revert_pr(sha, title, body))
        except Exception as err:  # noqa: BLE001 - a conflicting revert needs a person; one bug issue says so
            self.revert_failed(sha, merged, verdict, err)
            return
        self.state["decided"][verdict["run"]] = sha
        self.state["handled"][sha] = "reverted"
        if opened:
            pr, head = opened
            try:
                self.act(f"arm auto-merge on revert PR #{pr}", lambda: self.gh.arm_auto_merge(pr, head))
            except Exception as err:  # noqa: BLE001 - the PR exists; the guard must still follow it
                self.log("master_guard", action=f"arming auto-merge on revert PR #{pr} failed", error=str(err)[:300])
        else:
            pr = None
        note = (
            f"Reopened: master's push run failed a test after this issue's merge ({sha[:10]}), so it was "
            f"reverted" + (f" in PR #{pr}" if pr else "") + ".\n\n" + failure
        )
        for n in issues:
            self.act(f"reopen #{n}", lambda n=n: self.gh.reopen_issue(n, note))
            self.act(
                f"label #{n} status:todo",
                lambda n=n: self.gh.set_status(
                    n, "status:todo", ["status:in-progress", "status:in-review", "status:blocked"]
                ),
            )
        self.state["handled"][sha] = "reverted"
        if pr and not self.dry_run:
            self.state["revert"] = {
                "reverted_sha": sha,
                "pr": pr,
                "issues": issues,
                "run": verdict["run"],
                "url": verdict["url"],
                "tests": verdict_tests(verdict),
            }

    def revert_failed(self, sha: str, merged: dict, verdict: dict, err: Exception) -> None:
        """Files or updates one bug issue for a revert that could not be made, and marks the commit handled."""
        self.log("master_guard", action=f"revert of {sha[:10]} failed", error=str(err)[:300])
        pr = f" (PR #{merged['number']})" if merged.get("number") else ""
        body = (
            f"Master's push run failed a test after {sha[:10]}{pr}, but the automatic revert failed "
            f"(for example, a later merge builds on it): `{str(err)[:300]}`. Revert or fix it by hand.\n\n"
            + failure_text(verdict)
        )
        self.act(
            f"file or update the bug issue for the failed revert of {sha[:10]}",
            lambda: self.gh.file_or_update_issue(REVERT_BUG_TITLE, body, ["bug", "ci-health"]),
        )
        self.state["handled"][sha] = "revert-failed"

    def first_finished_after(self, commits: list[str], sha: str) -> dict | None:
        """The verdict of the oldest commit newer than `sha` whose run finished and was not superseded.

        `commits` is newest first. A commit older than the window means every listed commit is newer.
        A commit with a pending run (a superseded commit can have no push run at all), an infrastructure failure or a
        superseded run is skipped: only a run that passed or failed a test says anything about the revert."""
        newer = commits[: commits.index(sha)] if sha in commits else commits
        for later in reversed(newer):
            verdict = classify(self.gh.commit_check_runs(later))
            if verdict["kind"] in ("success", "test"):
                return verdict
        return None

    def revert_worked(self, commits: list[str], revert: dict, verdict: dict) -> bool:
        """True when a failed judging run does not show the revert failed, and logs why.

        Either none of the tests the revert was for failed (a different, new failure: the normal path handles it),
        or the newest finished master run passed every stage."""
        original, now = set(revert.get("tests") or []), set(verdict_tests(verdict))
        named = original and all(s["tests"] for s in verdict.get("stages", []))
        if named and not original & now:
            self.log("master_guard", action=f"revert PR #{revert['pr']} worked: its run failed other tests only")
            return True
        for sha in commits:
            newest = classify(self.gh.commit_check_runs(sha))
            if newest["kind"] in ("success", "test"):
                if newest["kind"] == "success":
                    self.log(
                        "master_guard",
                        action=f"revert PR #{revert['pr']} worked: a newer run passed",
                        run=newest["run"],
                    )
                    return True
                break
        return False

    def judge_revert(self, commits: list[str], merge_sha: str) -> dict:
        """The verdict of the run that shows whether the revert merged as `merge_sha` worked."""
        verdict = classify(self.gh.commit_check_runs(merge_sha))
        if verdict["kind"] == "cancelled":
            # No newer run on the revert's commit will come; every newer master commit contains the revert.
            verdict = self.first_finished_after(commits, merge_sha) or verdict
        return verdict

    def follow_revert(self, commits: list[str]) -> None:
        """Waits for the revert PR to merge and for master's run on it; stops on a failed one."""
        revert = self.state["revert"]
        if not revert.get("merge_sha"):
            state, merge_sha = self.gh.pr_merge_commit(revert["pr"])
            if state == "CLOSED":
                self.log("master_guard", action=f"revert PR #{revert['pr']} closed unmerged")
                self.state["revert"] = None
                return
            if state != "MERGED" or not merge_sha:
                return
            revert["merge_sha"] = merge_sha
        verdict = self.judge_revert(commits, revert["merge_sha"])
        if verdict["kind"] in ("pending", "cancelled", "infra", "slow"):
            if verdict["kind"] == "infra":
                self.retry(
                    revert["merge_sha"], verdict, self.gh.commit_check_runs(revert["merge_sha"]), head=commits[0]
                )
            limit = self.cfg.get("revert_wait_seconds", REVERT_WAIT_SECONDS)
            since = revert.setdefault("merged_seen_at", self.clock())
            if self.clock() - since > limit:
                self.log("master_guard", action=f"gave up waiting for a run on revert PR #{revert['pr']}", limit=limit)
                self.state.setdefault("history", []).append(revert)
                self.state["revert"] = None
            return
        self.state.setdefault("history", []).append(revert)
        self.state["revert"] = None
        if verdict["kind"] == "success":
            self.log("master_guard", action=f"revert PR #{revert['pr']} turned master green")
            return
        if self.revert_worked(commits, revert, verdict):
            return
        body = (
            f"The scheduler reverted {revert['reverted_sha'][:10]} after master's push run failed a test, and "
            f"master's run on the revert (PR #{revert['pr']}, {revert['merge_sha'][:10]}) failed too. The "
            "scheduler stopped reverting. Find what breaks master, fix or revert it, then create "
            "the file `.pm/GUARD_RESUME`. The scheduler restarts the guard within one poll.\n\n"
            f"- first run: [{revert['run']}]({revert['url']})\n- run on the revert:\n" + failure_text(verdict)
        )
        self.act(
            "file the needs-human issue for a failed revert",
            lambda: self.gh.file_or_update_issue(
                "ci: master is still red after an automatic revert", body, ["needs-human", "area:ops", "ci-health"]
            ),
        )
        self.state["stopped"] = {"revert_pr": revert["pr"], "run": verdict["run"]}
