#!/usr/bin/env python3
"""The report of master's newest results (scripts/agents/master-result.py)."""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

SCRIPT = Path(__file__).with_name("master-result.py")
spec = importlib.util.spec_from_file_location("master_result", SCRIPT)
assert spec is not None
assert spec.loader is not None
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

DAILY = ["sim-5", "sim-6", "perf"]


def check(number: int, stage: str, conclusion: str, text: str = "", minutes: int = 10) -> dict[str, Any]:
    return {
        "id": number,
        "name": f"stage: {stage}",
        "conclusion": conclusion,
        "started_at": "2026-12-23T07:00:00Z",
        "completed_at": f"2026-12-23T07:{minutes:02}:00Z",
        "output": {"title": f"{stage} {conclusion}", "text": text},
    }


FAILED = (
    "FAILED tests/sim/test_a.py::test_x[1] - assert 1 == 2\nFAILED tests/sim/test_a.py::test_x[1] - again\n---\nlog"
)
RUNS = {
    "replaced": [check(1, "unit", "skipped"), check(2, "sim", "skipped")],
    "newest": [
        check(3, "unit", "success"),
        check(4, "sim", "success"),
        check(5, "sim", "failure", FAILED),
        check(6, "quick", "failure", FAILED),
        check(7, "sim-5", "failure", FAILED.replace("test_a", "test_daily")),
        check(8, "sim-6", "skipped"),
    ],
    "between": [check(10, "unit", "success"), check(11, "sim-5", "failure", FAILED)],
    "good": [check(20, "unit", "success"), check(21, "sim-5", "success"), check(22, "sim-6", "success")],
    "older": [check(30, "unit", "failure"), check(31, "sim-5", "success")],
}


def files(names: list[str]) -> dict[str, frozenset[str]]:
    return {name: frozenset({name}) for name in names}


def answer(path: str) -> Any:
    if path.startswith("commits?"):
        found = [{"sha": sha, "commit": {"committer": {"date": "2026-12-23T07:00:00Z"}}} for sha in RUNS]
        return found if path.endswith("&page=1") else []
    return {"check_runs": RUNS[path.split("/")[1]]}


class MasterResult(unittest.TestCase):
    def test_a_stopped_stage_names_the_files_it_did_not_run(self) -> None:
        missed = "NOT RUN tests/sim/test_b.py: 87 of 130 tests"
        lines = mr.failures("sim-2", check(1, "sim-2", "failure", f"FAILED tests/x.py::a\n---\n{missed}\nstopped\n"))
        self.assertEqual(lines, ["  sim-2: 1 failed", f"    {missed}", "    tests/x.py::a"])

    def run_main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with (
            mock.patch.object(mr, "ask", answer),
            mock.patch.object(mr.sim_due, "stages", lambda: DAILY),
            mock.patch.object(mr.sim_due, "FULL_SINCE", "2026-12-23T06:00:00Z"),
            mock.patch.object(mr.sim_due, "fetch", lambda commits: None),
            mock.patch.object(mr.sim_due, "files_now", files),
            mock.patch.object(mr.sim_due, "files_at", lambda sha: files(DAILY)),
            contextlib.redirect_stdout(out),
        ):
            return mr.main(list(argv)), out.getvalue()

    def test_it_names_the_failed_tests_and_the_last_commit_on_which_a_red_daily_stage_was_green(self) -> None:
        status, out = self.run_main()
        self.assertEqual(status, 1)
        self.assertIn("quick stages on newest: 1 failure, 1 success\n", out)
        self.assertEqual(out.count("tests/sim/test_a.py::test_x[1]"), 1)
        self.assertIn("daily stages: 1 green, 1 red, 1 without a result\n  without a result: perf\n", out)
        self.assertIn("  sim-5: 1 failed, on newest, last green on good\n    tests/sim/test_daily.py::test_x[1]\n", out)

    def test_one_commit_can_be_asked_for(self) -> None:
        status, out = self.run_main("good")
        self.assertEqual((status, out), (0, "run of good: 3 success\n"))


if __name__ == "__main__":
    unittest.main()
