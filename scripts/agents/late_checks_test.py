#!/usr/bin/env python3
"""Tests scripts/agents/late_checks.py through `Scheduler.poll`: a local stand-in for the build service, the
real gate (`mapgen.build.engine_gate`) on a checkout of the tested commit, and fake GitHub data.

  python3 scripts/agents/late_checks_test.py   (also run by `make test`)
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in the checkout
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scheduler_test as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mapgen.build.plugin_source import source_sha256  # noqa: E402

TOKEN = "service-token"
PLUGIN = {"mapgen_puppet.sp": b"// puppet\n"}
GOLDEN = {
    "weapons": {"weapon_m4a1": "rifle"},
    "values": [
        {"name": "crouch_eye", "status": "measured", "expected": 36.0, "tolerance": 0.5},
        {"name": "jump_apex", "status": "measured", "expected": 49.75, "tolerance": 0.5},
    ],
}


def build_id(n: int) -> str:
    return f"build-{n:026d}"


class Service(http.server.BaseHTTPRequestHandler):
    """The calls of the build service that a late check needs; the test sets `builds` and `records`."""

    builds: dict = {}
    records: list = []

    def do_GET(self):
        parts = self.path.strip("/").split("/")
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.answer(401, {})
        if parts == ["gate-timeouts"]:
            return self.answer(200, {"builds": self.records})
        build = self.builds.get(parts[1]) if parts[0] == "builds" else None
        if build is None:
            return self.answer(404, {"error": "no such build"})
        if len(parts) == 2:
            return self.answer(
                200, {"state": build["state"], "failure": build.get("failure"), "files": sorted(build["files"])}
            )
        return self.answer(200, build["files"][parts[2]])

    def answer(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def finished(jump: float = 49.75, eye: float = 36.0, state: str = "succeeded", **extra) -> dict:
    summary = {"plugin": "tar", "plugin_sha256": source_sha256(PLUGIN), **extra.pop("summary", {})}
    measure = {"jump_apex": {"value": jump}, "crouch_eye": {"value": eye}}
    return {"state": state, "files": {"summary.json": summary, "measure.json": measure}, **extra}


class LateChecksTest(unittest.TestCase):
    def setUp(self):
        st.SchedulerTest.setUp(self)
        self.gh.snap = st.snap()
        self.gh.pr_author = lambda number: "app/ghgate"
        self.commit = self.push_tested_commit()
        self.service = http.server.ThreadingHTTPServer(("127.0.0.1", 0), type("Local", (Service,), {}))
        self.handler = self.service.RequestHandlerClass
        threading.Thread(target=self.service.serve_forever, daemon=True).start()
        os.environ["MAPGEN_BUILD_URL"] = f"http://127.0.0.1:{self.service.server_address[1]}"
        os.environ["MAPGEN_BUILD_TOKEN"] = TOKEN

    def tearDown(self):
        os.environ.pop("MAPGEN_BUILD_URL", None)
        os.environ.pop("MAPGEN_BUILD_TOKEN", None)
        self.service.shutdown()
        self.service.server_close()
        st.SchedulerTest.tearDown(self)

    def push_tested_commit(self) -> str:
        """A pull request's head that no branch holds, as after a merge: the gate's code, the plugin and the
        golden values. Master has none of them, so a check judged with master's files cannot pass."""
        origin = self.repo.parent / "origin.git"
        st.git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=origin)
        other = self.repo.parent / "other"
        st.git("clone", "-q", str(origin), str(other), cwd=self.repo.parent)
        files = {"tests/fixtures/engine_golden.json": json.dumps(GOLDEN).encode()}
        for folder in ("src/mapgen", "src/mapgen/build"):
            files |= {f"{folder}/{p.name}": p.read_bytes() for p in (ROOT / folder).glob("*.py")}
        files |= {f"images/builder/sourcemod/{name}": data for name, data in PLUGIN.items()}
        for name, data in files.items():
            (other / name).parent.mkdir(parents=True, exist_ok=True)
            (other / name).write_bytes(data)
        st.git("add", *files, cwd=other)
        st.git("-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "pr", cwd=other)
        st.git("push", "-q", "origin", "HEAD:refs/pull/4075/head", cwd=other)
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=other, capture_output=True, text=True).stdout.strip()

    def record(self, n: int, build: dict, commit: str | None = None) -> str:
        self.handler.builds = {**self.handler.builds, build_id(n): build}
        self.handler.records = [
            *self.handler.records,
            {"build_id": build_id(n), "pull_request": 4075, "commit": commit or self.commit},
        ]
        return build_id(n)

    def poll(self) -> list:
        """One poll that is due; returns the issues the scheduler has filed or commented on so far."""
        self.sched.state["housekeeping"].pop("late_checks", None)
        self.sched.poll()
        return [w for w in self.gh.writes if w[0] == "issue"]

    def test_a_late_failure_is_reported_with_the_build_the_pull_request_and_only_the_failed_values(self):
        build = self.record(1, finished(jump=40.0))
        [(_, title, body, labels)] = self.poll()
        self.assertEqual(title, "ci: engine check failed after its gate stopped waiting")
        self.assertEqual(labels, ("bug", "ci-health"))
        for text in (build, "#4075", self.commit, "FAIL jump_apex: mismatch (expected 49.75, got 40.0)"):
            self.assertIn(text, body)
        self.assertNotIn("crouch_eye", body)
        self.assertEqual(list((self.repo / ".claude" / "worktrees").glob("late-check-*")), [])

    def test_a_check_that_ends_failed_is_reported_with_its_errors(self):
        self.record(
            1, finished(state="failed", failure="engine_check_failed", summary={"errors": ["run aim: timeout"]})
        )
        [(_, _, body, _)] = self.poll()
        self.assertIn("FAIL: the check failed: engine_check_failed", body)
        self.assertIn("run aim: timeout", body)

    def test_a_late_pass_reports_nothing(self):
        build = self.record(1, finished())
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.sched.state["late_checks"]["done"], {build: "no action: passed"})

    def test_a_build_is_reported_once_also_after_a_restart(self):
        self.record(1, finished(jump=40.0))
        self.assertEqual(len(self.poll()), 1)
        self.assertEqual(len(self.poll()), 1)
        self.sched.state = json.loads(self.sched.state_path.read_text())
        self.assertEqual(len(self.poll()), 1)
        self.record(2, finished(jump=41.0))
        issues = self.poll()
        self.assertEqual(len(issues), 2)
        self.assertIn(build_id(2), issues[1][2])
        self.assertNotIn(build_id(1), issues[1][2])

    def test_a_poll_that_crashes_after_the_report_does_not_report_the_build_again(self):
        self.record(1, finished(jump=40.0))
        real = self.sched.report_repeated_infra_failures

        def crash(snap):
            raise KeyboardInterrupt

        self.sched.report_repeated_infra_failures = crash
        with self.assertRaises(KeyboardInterrupt):
            self.poll()
        self.sched.report_repeated_infra_failures = real
        self.sched.state = self.sched.load_state()
        self.assertEqual(len(self.poll()), 1)

    def test_a_running_build_is_read_again_until_it_ends(self):
        build = self.record(1, {"state": "running", "files": {}})
        self.assertEqual(self.poll(), [])
        self.handler.builds = {build: finished(jump=40.0)}
        self.assertEqual(len(self.poll()), 1)

    def test_an_issue_that_could_not_be_filed_is_filed_on_the_next_poll(self):
        self.record(1, finished(jump=40.0))
        real = self.gh.file_or_update_issue

        def down(*args):
            raise RuntimeError("gh: HTTP 502")

        self.gh.file_or_update_issue = down
        self.assertEqual(self.poll(), [])
        self.gh.file_or_update_issue = real
        self.assertEqual(len(self.poll()), 1)

    def test_a_check_that_cannot_be_judged_is_reported_after_five_tries_and_hides_no_other(self):
        bad = self.record(1, finished(), commit="f" * 40)
        self.record(2, finished(jump=40.0))
        for _ in range(4):
            self.assertEqual([build_id(2) in w[2] for w in self.poll()], [True])
        issues = self.poll()
        self.assertEqual(len(issues), 2)
        self.assertIn(bad, issues[1][2])
        self.assertIn("could not be judged in 5 tries", issues[1][2])
        self.assertEqual(len(self.poll()), 2)

    def test_the_code_of_an_untrusted_author_is_not_run_and_the_check_is_left_to_a_person(self):
        self.gh.pr_author = lambda number: "stranger"
        self.sched.checkout = lambda *args: self.fail("checked out an untrusted commit")
        self.record(1, finished(jump=40.0))
        [(_, _, body, _)] = self.poll()
        self.assertIn("Read it by hand", body)

    def test_a_build_the_service_no_longer_lists_leaves_the_state(self):
        self.record(1, finished())
        self.poll()
        self.handler.records = []
        self.poll()
        self.assertEqual(self.sched.state["late_checks"], {"done": {}, "errors": {}})

    def test_a_dry_run_reports_nothing_and_keeps_the_build_for_later(self):
        self.record(1, finished(jump=40.0))
        self.sched.dry_run = True
        self.assertEqual(self.poll(), [])
        self.assertIn(f"{build_id(1)}: failed, report", self.sched.out.getvalue())
        self.sched.dry_run = False
        self.assertEqual(len(self.poll()), 1)

    def test_without_the_service_variables_nothing_is_read(self):
        self.record(1, finished(jump=40.0))
        del os.environ["MAPGEN_BUILD_TOKEN"]
        self.assertEqual(self.poll(), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
