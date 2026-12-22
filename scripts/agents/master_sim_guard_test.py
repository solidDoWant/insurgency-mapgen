#!/usr/bin/env python3
"""Tests for master_sim_guard.py with the real master guard. Run: python3 scripts/agents/master_sim_guard_test.py"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import master_sim_guard  # noqa: E402

A, B, C, D, E, F = (x * 40 for x in "abcdef")
R = "r" * 40
TEST = "tests/sim/test_x.py::test_one"


class Port:
    """GitHub, for the guard. Every merge changes the failing test's own file unless `changes` says otherwise."""

    def __init__(self, master):
        self.master, self.changes, self.writes, self.merged = master, {}, [], {}

    def master_commits(self, count):
        return self.master[:count]

    def commit_changes(self, sha):
        return None, self.changes.get(sha, ["tests/sim/test_x.py"])

    def test_inputs(self, sha, tests):
        return {t: [t] for t in tests}

    def commit_prs(self, sha):
        return []

    def open_revert_pr(self, sha, title, body):
        self.writes.append(("revert", sha[0], body))
        return 7, "head"

    def arm_auto_merge(self, pr, sha):
        pass

    def pr_merge_commit(self, pr):
        return ("MERGED", self.merged[pr]) if pr in self.merged else ("OPEN", None)

    def file_or_update_issue(self, title, body, labels):
        self.writes.append(("issue", title))


def tests_of(name):
    return f"tests/sim/test_{name}.py"


class SimGuardTest(unittest.TestCase):
    """Commits are A (oldest) to F. A result names the files by a letter; `test_x.py::test_one` is the failed test."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.state, self.now = {}, 0

    def keep(self, sha, red="", new="", passed="xyz", lost="", **more):
        files = {tests_of(f): {"state": "passed"} for f in passed}
        files |= {tests_of(f): {"state": "failed", "tests": [f"{tests_of(f)}::test_one"]} for f in red}
        files |= {tests_of(f): {"state": "no-result"} for f in lost}
        result = {
            "commit": sha,
            "state": "failure" if red else "success",
            "files": files,
            "new": [tests_of(f) for f in new],
        }
        (self.folder / f"{sha}.json").write_text(json.dumps({**result, **more}))

    def step(self, port):
        self.lines = []
        log = lambda kind, **f: self.lines.append(f.get("decision") or f.get("action"))  # noqa: E731
        cfg = {"commits": 10, "history_commits": 100}
        master_sim_guard.SimGuard(port, self.folder, "o/r", self.state, cfg, log, clock=lambda: self.now).step()
        return port.writes

    def reverted(self, port):
        return [w[1] for w in self.step(port) if w[0] == "revert"]

    def revert_b(self, *later, red="x"):
        """B broke x and its revert R is merged, with `later` commits above it."""
        self.keep(A)
        self.keep(C, red=red, new="x", culprit=B)
        port = Port([C, B, A])
        self.assertEqual(self.reverted(port), ["b"])
        port.merged[7], port.master = R, [*later, R, C, B, A]
        return port

    def test_the_merge_that_the_search_found_is_reverted(self):
        for culprit in (D, C, B):
            with self.subTest(culprit[0]):
                self.state = {}
                self.keep(A)
                self.keep(D, red="xy", new="x", culprit=culprit)
                writes = self.step(Port([D, C, B, A]))
                self.assertEqual([w[:2] for w in writes], [("revert", culprit[0])])
                self.assertIn(TEST, writes[0][2])
                self.assertNotIn("test_y", writes[0][2])

    def test_an_older_red_result_does_not_take_the_blame(self):
        for handled in ({}, {B: "not-tied"}, {B: "reverted"}):
            for red in ("x", "xy"):
                with self.subTest(handled=handled, red=red):
                    self.state = {"handled": dict(handled)}
                    self.keep(A)
                    self.keep(B, red="y", new="y", culprit=B)
                    self.keep(C, red=red, new="x", culprit=C)
                    self.assertEqual(self.reverted(Port([C, B, A])), ["c"])

    def test_a_failure_that_waited_for_another_revert_is_still_reverted(self):
        self.keep(A)
        self.keep(B, red="y", new="y", culprit=B)
        self.keep(C, red="y")
        port = Port([C, B, A])
        port.changes[B] = [tests_of("y")]
        self.assertEqual(self.reverted(port), ["b"])

    def test_a_file_that_passed_in_between_clears_the_older_merge(self):
        self.keep(A)
        self.keep(B, red="x", new="x", culprit=B)
        self.keep(C)
        self.keep(D, red="x", new="x")  # its search still runs
        self.assertEqual(self.reverted(Port([D, C, B, A])), [])

    def test_nothing_is_reverted_before_the_search_ends_or_without_its_answer(self):
        self.keep(A)
        for more in ({}, {"searched": True}):
            self.keep(D, red="x", new="x", **more)
            self.assertEqual(self.step(Port([D, C, B, A])), [])

    def test_no_result_reverts_nothing(self):
        self.assertEqual(self.step(Port([B, A])), [])
        self.assertEqual(self.lines, ["no action: no result"])
        for more in ({"state": "error"}, {"state": "running"}, {"partial": True}):
            self.keep(B, red="x", new="x", culprit=B, **more)
            self.assertEqual(self.step(Port([B, A])), [])

    def test_a_failure_that_the_merge_cannot_cause_is_reported_once_as_flaky(self):
        self.keep(A)
        self.keep(B, red="x", new="x", culprit=B)
        port = Port([B, A])
        port.changes[B] = ["docs/x.md"]
        for _ in range(2):
            self.assertEqual(self.step(port), [("issue", f"flaky test: {TEST}")])

    def test_a_newer_green_result_ends_it(self):
        self.keep(A)
        self.keep(B, red="x", new="x", culprit=B)
        self.keep(D)
        self.assertEqual(self.step(Port([D, C, B, A])), [])

    def test_a_revert_that_worked_makes_room_for_the_next(self):
        for name, red in (("green", ""), ("another old failure", "y")):
            with self.subTest(name):
                self.state = {}
                port = self.revert_b(E, red="xy" if red else "x")
                self.step(port)
                self.assertTrue(self.state["revert"])
                self.keep(E, red=red)
                self.step(port)
                self.assertIsNone(self.state["revert"])
                self.assertNotIn("stopped", self.state)
                self.assertEqual([w[0] for w in port.writes], ["revert"])
                (self.folder / f"{E}.json").unlink()

    def test_a_revert_that_did_not_help_stops_the_guard(self):
        port = self.revert_b(E)
        self.keep(E, red="x")
        self.step(port)
        self.assertEqual(self.state["stopped"], {"revert_pr": 7, "run": "master-sim-" + "e" * 10})
        self.assertEqual(port.writes[-1], ("issue", "ci: master is still red after an automatic revert"))
        self.assertEqual(self.step(port), port.writes)
        self.assertEqual(self.lines, ["no action: the guard is stopped"])

    def test_one_result_without_the_failure_shows_that_the_revert_worked(self):
        for reds in ({E}, {F}):
            with self.subTest(reds):
                self.state = {}
                port = self.revert_b(F, E)
                for sha in (E, F):
                    self.keep(sha, red="x" if sha in reds else "")
                self.step(port)
                self.assertIsNone(self.state["revert"])
                self.assertNotIn("stopped", self.state)
                for sha in (E, F):
                    (self.folder / f"{sha}.json").unlink()

    def test_a_result_without_the_reverted_file_does_not_judge_the_revert(self):
        port = self.revert_b(F, E)
        self.keep(E, red="y", passed="z", lost="x")
        self.step(port)
        self.assertTrue(self.state["revert"])
        self.keep(F)
        self.step(port)
        self.assertIsNone(self.state["revert"])

    def test_another_test_of_the_file_is_no_failed_revert_but_a_file_without_names_is(self):
        for tests, stopped in ([f"{tests_of('x')}::test_two"], False), ([], True):
            with self.subTest(tests):
                self.state = {}
                port = self.revert_b(E)
                self.keep(E, red="x")
                result = json.loads((self.folder / f"{E}.json").read_text())
                result["files"][tests_of("x")]["tests"] = tests
                (self.folder / f"{E}.json").write_text(json.dumps(result))
                self.step(port)
                self.assertEqual("stopped" in self.state, stopped)


if __name__ == "__main__":
    unittest.main()
