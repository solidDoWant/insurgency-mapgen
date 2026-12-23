#!/usr/bin/env python3
"""Tests for master_push_runs.py with the real master guard. Run: python3 scripts/agents/master_push_runs_test.py"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import master_guard  # noqa: E402
import master_push_runs  # noqa: E402

A, B, C, D, E = (x * 40 for x in "abcde")
R = "r" * 40
TEST = "tests/sim/test_x.py::test_one"


def check(name, conclusion, text="", run="r1", **more):
    url = f"https://ci/pipelineruns/{run}"
    more = {"status": "completed", "started_at": "1", "completed_at": "2", **more}
    return {"id": 1, "name": name, "conclusion": conclusion, "details_url": url, "output": {"text": text}, **more}


class PushRunsTest(unittest.TestCase):
    """The push run without its simulator stages."""

    def judge(self, *stages, push="failure", text=""):
        class Checks:
            def commit_check_runs(self, sha):
                return [check(master_guard.PUSH_CHECK, push, text), *(check(f"stage: {n}", *s) for n, *s in stages)]

        view = master_push_runs.PushRuns(Checks())
        return master_guard.classify(view.commit_check_runs(A)), view.reports

    def test_a_failure_only_in_simulator_stages_is_reported_and_blames_nobody(self):
        for name in ("sim", "sim-12", "sim-pipeline", "sim-slow-2"):
            verdict, reports = self.judge(("lint", "success"), (name, "failure", f"FAILED {TEST} - x"))
            self.assertEqual(verdict["kind"], "success", name)
            self.assertIn(f"`stage: {name}`: `{TEST}`", reports["r1"])

    def test_the_two_results_of_a_run_count_for_nothing_of_their_own(self):
        red = f"FAILED {TEST} - x"
        stages = [("lint", "success"), ("sim-9", "failure", red), ("daily", "failure", red), ("quick", "success")]
        verdict, reports = self.judge(*stages)
        self.assertEqual(verdict["kind"], "success")
        self.assertNotIn("stage: daily", reports["r1"])

    def test_another_failed_stage_still_counts(self):
        unit = "tests/ci/test_y.py::test_two"
        verdict, reports = self.judge(
            ("sim", "failure", f"FAILED {TEST} - x"), ("unit", "failure", f"FAILED {unit} - x")
        )
        self.assertEqual((verdict["kind"], master_guard.verdict_tests(verdict)), ("test", [unit]))
        self.assertEqual(list(reports), ["r1"])
        verdict, reports = self.judge(("simple", "failure", f"FAILED {unit} - x"))
        self.assertEqual((verdict["kind"], reports), ("test", {}))

    def test_a_failure_of_the_machines_is_still_retried(self):
        marker = next(iter(master_guard.INFRA_MARKERS))
        marker = marker if isinstance(marker, str) else marker[0]
        verdict, _ = self.judge(("sim", "failure"), ("lint", "success"), text=marker)
        self.assertEqual(verdict["kind"], "infra")

    def test_a_run_that_is_still_going_is_not_reported_yet(self):
        verdict, reports = self.judge(("sim", "failure", f"FAILED {TEST} - x"), text="CI has Started")
        self.assertEqual(reports, {})
        self.assertNotEqual(verdict["kind"], "success")

    def test_a_run_without_a_failed_simulator_stage_is_unchanged(self):
        for push, stage, kind in (("success", "success", "success"), ("success", "skipped", "success")):
            verdict, reports = self.judge(("sim", stage), ("lint", "success"), push=push)
            self.assertEqual((verdict["kind"], reports), (kind, {}))
        verdict, reports = self.judge(push="failure")
        self.assertEqual((verdict["kind"], reports), ("infra", {}))


if __name__ == "__main__":
    unittest.main()
