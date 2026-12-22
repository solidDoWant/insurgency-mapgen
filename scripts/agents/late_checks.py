"""Reports an engine check that failed after its pull request gate had stopped waiting for it.

The gate (`mapgen.build.engine_gate`) passes when its build is still running after its wait, and records the
build, the pull request and the commit on the build service. The scheduler calls `LateChecks.step` every few
minutes. For each recorded build that has finished, the step judges it as the gate would have, and:

- a check that passes is not reported;
- a check that fails goes to one open `bug` issue, where the master guard's reports go too, with the build id,
  the pull request and the values that failed;
- a check that cannot be judged (its pull request is not by a trusted author, or the judging failed
  `MAX_ERRORS` times) is reported in the same issue, so that a person reads it.

Each build is reported at most once: the state holds the builds that are done, for as long as the service
lists them (it keeps a build for 14 days). The rules are in docs/dev/ci-guard.md.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Protocol

ISSUE_TITLE = "ci: engine check failed after its gate stopped waiting"
LABELS = ["bug", "ci-health"]
MAX_ERRORS = 5
MAX_LINES = 60
MAX_LINE = 300
# The gate's lines that say why a check fails: `FAIL ...`, and the check's own errors, indented by 2 spaces.
FAILURE_LINE_RE = re.compile(r"(?:FAIL|  \S)")
BUILD_RE = re.compile(r"build-[0-9A-Z]{26}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")


class Port(Protocol):
    def gate_timeouts(self) -> list[dict]:
        """The service's records: `{"build_id", "pull_request", "commit"}`."""

    def trusted_pr(self, pr: int) -> bool:
        """Whether the code of this pull request may run here."""

    def judge(self, build_id: str, commit: str) -> tuple[bool | None, str]:
        """Whether the build passes the gate of `commit` (None while it runs), and the gate's output."""

    def file_or_update_issue(self, title: str, body: str, labels: list[str]) -> int | None: ...


def failure_lines(output: str) -> list[str]:
    lines = [line[:MAX_LINE].replace("```", "'''") for line in output.splitlines() if FAILURE_LINE_RE.match(line)]
    if len(lines) > MAX_LINES:
        lines = lines[:MAX_LINES] + [f"... and {len(lines) - MAX_LINES} more lines"]
    return lines


def report_body(check: dict, what: str, lines: list[str]) -> str:
    return (
        f"The engine check of PR #{check['pull_request']} {what} The gate had stopped waiting for it, so the "
        f"pull request passed without this result.\n\n- build: `{check['build_id']}`\n"
        f"- pull request: #{check['pull_request']}\n- commit: {check['commit']}\n\n"
        + ("```text\n" + "\n".join(lines) + "\n```\n\n" if lines else "")
        + "The build service keeps the build's files for 14 days after its start."
    )


class LateChecks:
    """One step per scheduler poll. `state` is this module's part of the scheduler state."""

    def __init__(self, port: Port, state: dict, log: Callable[..., Any], dry_run: bool = False):
        self.port, self.state, self.log, self.dry_run = port, state, log, dry_run
        self.state.setdefault("done", {})
        self.state.setdefault("errors", {})

    def decide(self, build: str, decision: str) -> None:
        self.log("late_checks", build=build, decision=decision, line=f"{build}: {decision}", dry_run=self.dry_run)

    def finish(self, check: dict, decision: str, body: str | None = None) -> None:
        """Logs the decision, reports `body` if there is one, and only then marks the build done."""
        self.decide(check["build_id"], decision)
        if self.dry_run:
            return
        if body is not None:
            self.port.file_or_update_issue(ISSUE_TITLE, body, LABELS)
        self.state["done"][check["build_id"]] = decision
        self.state["errors"].pop(check["build_id"], None)

    def step(self) -> None:
        checks = [
            c
            for c in self.port.gate_timeouts()
            if BUILD_RE.fullmatch(str(c.get("build_id")))
            and COMMIT_RE.fullmatch(str(c.get("commit")))
            and isinstance(c.get("pull_request"), int)
        ]
        listed = {c["build_id"] for c in checks}
        for table in ("done", "errors"):
            self.state[table] = {b: v for b, v in self.state[table].items() if b in listed}
        for check in checks:
            if check["build_id"] not in self.state["done"]:
                self.read(check)

    def read(self, check: dict) -> None:
        build = check["build_id"]
        try:
            if not self.port.trusted_pr(check["pull_request"]):
                what = "was not judged, because the author of the pull request is not trusted here. Read it by hand."
                self.finish(check, "untrusted author, report", report_body(check, what, []))
                return
            passed, output = self.port.judge(build, check["commit"])
        except Exception as err:  # noqa: BLE001 - one bad build must not hide the others
            count = self.state["errors"].get(build, 0) + 1
            self.state["errors"][build] = count
            if count < MAX_ERRORS:
                self.decide(build, f"could not be judged ({count} of {MAX_ERRORS}): {str(err)[:300]}")
                return
            what = f"could not be judged in {MAX_ERRORS} tries. Read it by hand."
            lines = [line[:MAX_LINE].replace("```", "'''") for line in str(err).splitlines()[-MAX_LINES:]]
            self.finish(check, "could not be judged, report", report_body(check, what, lines))
            return
        if passed is None:
            self.decide(build, "no action: still running")
        elif passed:
            self.finish(check, "no action: passed")
        else:
            self.finish(check, "failed, report", report_body(check, "failed.", failure_lines(output)))
