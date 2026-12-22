#!/usr/bin/env python3
"""Tests for master-sim.py. Run: python3 scripts/agents/master-sim_test.py"""

import fcntl
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("master_sim", Path(__file__).with_name("master-sim.py"))
ms = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ms)

A, B, C, D, E, F = (x * 40 for x in "abcdef")


def result(sha, state="success", total=None, **files):
    outcomes = {f"tests/sim/test_{n}.py": o if isinstance(o, dict) else {"state": o} for n, o in files.items()}
    return {"commit": sha, "state": state, "partial": False, "total": total or len(outcomes), "files": outcomes}


def failed(*tests):
    return {"state": "failed", "tests": list(tests)}


class Steps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.line = [A]  # master's commits, newest first
        self.unit, self.results = "inactive", []  # on the runner, newest first
        self.reachable, self.now = True, 1_000_000.0
        self.posted, self.started, self.pushed, self.absent = [], [], [], []
        self.said = []
        self.by_hand, self.fails = False, ""  # `fails`: the command that fails

    def fake(self, command, timeout=60):
        done = subprocess.CompletedProcess(command, 0, "", "")
        if self.fails and self.fails in " ".join(command):
            done.returncode, done.stderr = 1, "no"
            return done
        if command[:2] == ["git", "rev-list"]:
            done.stdout = "\n".join(self.line)
        elif command[:3] == ["git", "cat-file", "-e"]:
            done.returncode = 1 if tuple(command[3].split(":")) in self.absent else 0
        elif command[:2] == ["gh", "api"]:
            fields = dict(x.split("=", 1) for x in command if "=" in x)
            self.assertEqual(fields["context"], "master-sim")
            self.assertLessEqual(len(fields["description"]), 140)
            self.posted.append((command[2].rsplit("/", 1)[1][0], fields["state"], fields["description"]))
        elif command[0] == "ssh" and not self.reachable:
            done.returncode, done.stderr = 255, "connection timed out"
        elif command[0] == "ssh" and command[-1] == ms.READ:
            busy = "busy\n" if self.by_hand else ""
            done.stdout = f"unit {self.unit}\n{busy}" + "".join(json.dumps(r, indent=1) + "\n" for r in self.results)
        elif command[0] == "ssh":
            self.assertIn("--unit=master-sim ", command[-1])
            self.ran = command[-1].rsplit("master-sim-run.py ", 1)[1].rstrip("'").split()
            self.started.append(self.ran[0][0])
            self.unit = "active"
        else:
            self.assertIn("push", command)
            self.pushed.append(command[-1])
        return done

    def step(self, **options):
        tick = ms.Tick(self.folder, "u@runner", run=self.fake, clock=lambda: self.now, say=self.said.append, **options)
        try:
            tick()
        finally:
            tick.save()

    def test_it_starts_the_newest_commit_and_posts_pending(self):
        self.line = [B, A]
        self.step()
        self.assertEqual((self.started, self.pushed), (["b"], [f"{B}:refs/heads/master-sim"]))
        self.assertEqual(self.posted, [("b", "pending", "running on the test runner")])

    def test_a_run_that_goes_on_is_never_replaced_and_the_next_starts_when_it_ends(self):
        self.step()
        self.line = [C, B, A]
        self.results = [result(A, "running", total=2, x="passed")]
        self.step()
        self.assertEqual(self.started, ["a"])
        self.unit, self.results = "inactive", [result(A, x="passed", y="proved")]
        self.step()
        self.assertEqual(self.started, ["a", "c"])
        self.assertIn(("a", "success", "2 files passed, 1 of them earlier with the same inputs"), self.posted)

    def test_a_finished_commit_is_not_started_again_and_posts_once(self):
        for state, outcome in (("success", "passed"), ("failure", failed("tests/sim/test_x.py::t"))):
            with self.subTest(state):
                self.results = [result(A, state, x=outcome)]
                self.posted.clear()
                self.step()
                self.step()
                self.assertEqual((self.started, len(self.posted)), ([], 1))

    def test_a_failure_shows_while_the_run_goes_on_and_names_the_merges_since_green(self):
        self.results = [result(A, x="passed")]
        self.step()
        self.unit, self.line = "active", [D, C, B, A]
        self.results.insert(0, result(C, "running", total=3, x=failed("tests/sim/test_x.py::test_one"), y="passed"))
        self.step()
        self.assertEqual(self.posted[-1], ("c", "failure", f"1 failed in 2 merges since {A[:8]}: test_x.py::test_one"))
        copy = json.loads((self.folder / "results" / f"{C}.json").read_text())
        self.assertEqual((copy["base"], copy["merges"], copy["new"]), (A, [C, B], ["tests/sim/test_x.py"]))

    def search(self, broken_by, files=("x",), absent=()):
        """Master is A to E, A was green and E is red. Runs the search; returns what ran, and the copy of E's result."""
        everything = [E, D, C, B, A]
        names = [f"tests/sim/test_{f}.py" for f in files]
        self.line, self.absent = [A], absent
        self.results = [result(A, **{f: "passed" for f in files}, y="passed")]
        self.step()
        self.line = everything
        self.results.insert(0, result(E, "failure", **{f: failed(f"{n}::t") for f, n in zip(files, names)}, y="passed"))
        ran = []
        for _ in range(6):
            self.started.clear()
            self.step()
            if not self.started:
                break
            sha = next(c for c in everything if c[0] == self.started[0])
            ran.append((sha[0], self.ran[1:]))
            bad = everything.index(sha) <= everything.index(broken_by)
            outcomes = {f: failed(f"{n}::t") if bad else "passed" for f, n in zip(files, names) if n in self.ran}
            self.results.insert(0, {**result(sha, "failure" if bad else "success", **outcomes), "partial": True})
            self.unit = "inactive"
        return ran, json.loads((self.folder / "results" / f"{E}.json").read_text())

    def test_the_merge_that_broke_a_file_is_searched_before_the_next_run(self):
        for broken_by, tried in ((E, "cd"), (D, "cd"), (C, "cb"), (B, "cb")):
            with self.subTest(broken_by[0]):
                self.setUp()
                ran, copy = self.search(broken_by)
                self.assertEqual("".join(sha for sha, _ in ran), tried)
                self.assertEqual(copy["culprit"], broken_by)
                self.assertEqual({p[0] for p in self.posted}, {"a", "e"})
                self.line = [F, *self.line]
                self.step()
                self.assertEqual(self.started, ["f"])

    def test_the_search_runs_only_the_failed_files_that_exist(self):
        ran, copy = self.search(
            B,
            files=("w", "x"),
            absent=[(C, "tests/sim/test_w.py"), (B, "tests/sim/test_x.py"), (B, "tests/sim/test_w.py")],
        )
        self.assertEqual(ran, [("c", ["tests/sim/test_x.py"])])
        self.assertEqual(copy["culprit"], C)

    def test_the_search_runs_the_three_shortest_files_and_is_silent_when_it_is_done(self):
        self.line = [A]
        names = "vwxyz"
        self.results = [result(A, **dict.fromkeys(names, "passed"))]
        self.step()
        self.line = [C, B, A]
        files = {n: {**failed(n), "seconds": 50 - i} for i, n in enumerate(names)}
        self.results.insert(0, result(C, "failure", **files))
        self.step()
        self.assertEqual(self.ran, [B, *(f"tests/sim/test_{n}.py" for n in "zyx")])
        self.unit = "inactive"
        self.results.insert(0, {**result(B, **dict.fromkeys("xyz", "passed")), "partial": True})
        self.step()
        self.said.clear()
        self.step()
        self.assertEqual((self.said, self.started), ([], ["b"]))

    def test_a_run_of_some_files_never_replaces_a_full_result(self):
        self.results = [result(A, x="passed", y="passed")]
        self.step()
        self.results.insert(0, {**result(A, "failure", x=failed("x")), "partial": True})
        self.step()
        self.assertEqual(json.loads((self.folder / "results" / f"{A}.json").read_text())["state"], "success")

    def test_only_the_newest_failures_are_searched_and_any_kind_of_pass_is_a_base(self):
        for state in ("passed", "proved", "flaky"):
            with self.subTest(state):
                self.setUp()
                self.line = [A]
                self.results = [result(A, x="passed", y="passed")]
                self.step()
                self.line = [B, A]
                self.results.insert(0, result(B, "failure", x=failed("x"), y=state))
                self.step()
                self.line = [C, B, A]
                self.results.insert(0, result(C, "failure", x=failed("x"), y=failed("y")))
                self.step()
                copy = json.loads((self.folder / "results" / f"{C}.json").read_text())
                self.assertEqual((copy["new"], copy["base"]), (["tests/sim/test_y.py"], B))

    def test_an_old_failure_is_not_blamed_on_a_new_merge(self):
        self.line = [A]
        self.results = [result(A, "failure", x=failed("x"), y="passed")]
        self.step()
        self.assertEqual(self.started, [])
        self.assertEqual(self.posted[-1][2], "1 failed: x")
        self.line = [B, A]
        self.results.insert(0, result(B, "failure", x=failed("x"), y=failed("y")))
        self.step()
        copy = json.loads((self.folder / "results" / f"{B}.json").read_text())
        self.assertEqual((copy["new"], copy["culprit"]), (["tests/sim/test_y.py"], B))
        self.line = [C, B, A]
        self.results.insert(0, result(C, "failure", x=failed("x"), y="passed"))
        self.step()
        copy = json.loads((self.folder / "results" / f"{C}.json").read_text())
        self.assertEqual((copy["new"], copy["base"], copy.get("culprit")), ([], None, None))

    def test_a_file_that_is_still_red_is_not_searched_again(self):
        self.line = [D, C, B, A]
        self.results = [
            result(D, "failure", x=failed("x")),
            result(B, "failure", x=failed("x")),
            result(A, x="passed"),
        ]
        self.step()
        self.assertEqual(self.started, [])
        copy = json.loads((self.folder / "results" / f"{D}.json").read_text())
        self.assertEqual((copy["new"], copy["base"], copy["merges"]), ([], None, []))

    def test_a_search_without_results_ends(self):
        self.line = [A]
        self.results = [result(A, x="passed")]
        self.step()
        self.line = [C, B, A]
        self.results.insert(0, result(C, "failure", x=failed("x")))
        for _ in range(ms.ATTEMPTS + 2):
            self.step()
            self.unit = "inactive"
        self.assertEqual(self.started, ["b"] * ms.ATTEMPTS)
        copy = json.loads((self.folder / "results" / f"{C}.json").read_text())
        self.assertIsNone(copy.get("culprit"))
        self.line.insert(0, D)
        self.step()
        self.assertEqual(self.started[-1], "d")

    def test_a_run_that_vanished_starts_again_and_then_is_an_error(self):
        for _ in range(ms.ATTEMPTS + 2):
            self.step()
            self.unit = "inactive"
        self.assertEqual(self.started, ["a"] * ms.ATTEMPTS)
        self.assertEqual(self.posted[-1], ("a", "error", "the run ended 3 times without a result"))
        self.line = [B, A]
        self.step()
        self.assertEqual(self.started[-1], "b")

    def test_an_unfinished_result_of_a_stopped_run_starts_it_again(self):
        self.results = [result(A, "running", total=2, x="passed")]
        for _ in range(ms.ATTEMPTS + 3):
            self.step()
            self.unit = "inactive"
        self.assertEqual(self.started, ["a"] * ms.ATTEMPTS)
        self.assertEqual([p[1] for p in self.posted], ["pending", "error"])

    def test_a_red_run_that_stopped_early_stays_red(self):
        self.results = [result(A, "running", total=2, x=failed("test_x.py::t"))]
        for _ in range(ms.ATTEMPTS + 2):
            self.step()
            self.unit = "inactive"
        self.assertEqual(self.started, ["a"] * ms.ATTEMPTS)
        red = [("a", "failure", "1 failed: test_x.py::t")]
        self.assertEqual(self.posted, red)
        again = result(A, "running", total=2)
        for unit, new in (("active", again), ("inactive", again), ("inactive", result(A, "error", y="no-result"))):
            with self.subTest(unit, state=new["state"]):
                self.unit, self.results = unit, [new]
                self.step()
                self.assertEqual(self.posted, red)
                copy = json.loads((self.folder / "results" / f"{A}.json").read_text())
                self.assertEqual(ms.failed_tests(copy), ["test_x.py::t"])
        self.results = [result(A, x="passed", y="passed")]
        self.step()
        self.assertEqual([p[1] for p in self.posted], ["failure", "success"])

    def test_nothing_starts_beside_a_run_that_was_started_by_hand(self):
        self.by_hand = True
        self.step()
        self.assertEqual(self.started, [])
        self.by_hand = False
        self.step()
        self.assertEqual(self.started, ["a"])

    def test_a_command_that_fails_is_tried_again(self):
        """A push that fails is no attempt, a start that fails is one, and a status GitHub refused is posted again."""
        for fails, attempts in (("git push", None), ("systemd-run", 1)):
            with self.subTest(fails):
                self.fails = fails
                with self.assertRaises(RuntimeError):
                    self.step()
                self.assertEqual(json.loads((self.folder / "state.json").read_text())["started"].get(A), attempts)
        self.results, self.fails = [result(A, x="passed")], "gh api"
        with self.assertRaises(RuntimeError):
            self.step()
        self.fails = ""
        self.step()
        self.assertEqual([p[:2] for p in self.posted], [("a", "success")])

    def test_the_script_that_reads_the_runner_works_in_a_shell(self):
        home = self.folder / "home"
        (home / "bin").mkdir(parents=True)
        (home / "bin" / "systemctl").write_text("#!/bin/sh\necho inactive\n")
        (home / "bin" / "systemctl").chmod(0o755)
        env = {**os.environ, "HOME": str(home), "PATH": f"{home}/bin:{os.environ['PATH']}"}

        def read():
            return subprocess.run(["bash", "-c", ms.READ], env=env, capture_output=True, text=True).stdout

        self.assertEqual(read(), "unit inactive\n")
        results = home / ".cache/master-sim/results"
        results.mkdir(parents=True)
        for i, sha in enumerate((A, B)):
            (results / f"{sha}.json").write_text(json.dumps(result(sha, x="passed")) + "\n")
            os.utime(results / f"{sha}.json", (i, i))
        (results / ".x.json.12").write_text("half")
        self.assertEqual([r["commit"] for r in ms.read_documents(read())], [B, A])
        with open(home / ".cache/master-sim/lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertTrue(read().startswith("unit inactive\nbusy\n{"))

    def test_files_without_a_result_run_again_and_then_are_an_error(self):
        lost = {"state": "no-result", "reason": "killed by SIGKILL"}
        for _ in range(ms.ATTEMPTS + 1):
            self.results = [result(A, "error", x=lost, y="passed")]
            self.step()
            self.unit = "inactive"
        self.assertEqual(self.started, ["a"] * ms.ATTEMPTS)
        self.assertEqual(self.posted[-1], ("a", "error", "1 files without a result: test_x.py"))

    def test_nothing_but_a_complete_run_is_green(self):
        for bad in (
            result(A, total=3, x="passed", y="passed"),
            result(A),
            result(A, "error", x="passed"),
            result(A, "strange", x="passed"),
            result(A, x={"state": "no-result"}),
            result(A, x=failed()),
        ):
            self.assertNotEqual(ms.status_of(bad)[0], "success", bad)
        self.assertEqual(ms.status_of(result(A, x="flaky"))[0], "success")
        self.assertIn("1 only at the second try", ms.status_of(result(A, x="flaky"))[1])

    def test_a_partial_run_and_a_commit_outside_master_post_nothing(self):
        self.unit = "active"
        self.results = [{**result(A, x="passed"), "partial": True}, result(D, x="passed")]
        self.step()
        self.assertEqual(self.posted, [])

    def test_a_silent_runner_is_reported_as_down_after_a_while_and_again_when_it_is_back(self):
        self.reachable = False
        self.step()
        self.assertEqual(self.posted, [])
        self.now += ms.DOWN_SECONDS
        self.step()
        self.assertEqual(self.posted[0][:2], ("a", "error"))
        self.assertIn("test runner down: no answer since 1970-01-12", self.posted[0][2])
        self.reachable = True
        self.step()
        self.assertEqual((self.started, self.posted[-1][:2]), (["a"], ("a", "pending")))
        self.reachable = False
        self.now += 60
        self.step()
        self.assertEqual(self.posted[-1][1], "pending")

    def test_a_red_status_stays_when_the_runner_goes_down(self):
        self.results = [result(A, "failure", x=failed("test_x.py::t"))]
        self.step()
        self.reachable = False
        self.step()
        self.now += ms.DOWN_SECONDS
        self.step()
        self.assertEqual([p[1] for p in self.posted], ["failure"])

    def test_a_dry_run_changes_nothing(self):
        self.results = [result(B, x="passed")]
        self.line = [A, B]
        self.step(dry_run=True)
        self.assertEqual((self.started, self.pushed, self.posted), ([], [], []))
        self.assertEqual([p.name for p in self.folder.rglob("*") if p.is_file()], [])

    def test_long_lists_of_tests_fit_into_a_status(self):
        tests = [f"tests/sim/test_file_{i}.py::test_with_a_rather_long_name_{i}" for i in range(9)]
        text = ms.status_of(result(A, "failure", x=failed(*tests)), " in 12 merges since 12345678")[1]
        self.assertLessEqual(len(text), 140)
        self.assertRegex(text, r"^9 failed in 12 merges since 12345678: test_file_0\.py::.* and \d more$")
        self.assertLessEqual(len(ms.status_of(result(A, "failure", x=failed("t.py::" + "x" * 300)))[1]), 140)


if __name__ == "__main__":
    unittest.main()
