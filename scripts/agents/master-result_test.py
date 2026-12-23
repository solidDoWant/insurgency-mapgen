#!/usr/bin/env python3
"""The report of master's newest quick and full run (scripts/agents/master-result.py)."""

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
        "started_at": "2026-12-23T04:00:00Z",
        "completed_at": f"2026-12-23T04:{minutes:02}:00Z",
        "output": {"title": f"{stage} {conclusion}", "text": text},
    }


FAILED = (
    "FAILED tests/sim/test_a.py::test_x[1] - assert 1 == 2\nFAILED tests/sim/test_a.py::test_x[1] - again\n---\nlog"
)
RUNS = {
    "replaced": [check(1, "unit", "skipped"), check(2, "sim", "skipped")],
    "quick": [
        check(3, "unit", "success"),
        check(4, "sim", "success"),
        check(5, "sim", "failure", FAILED),
        *(check(6 + i, name, "skipped") for i, name in enumerate(DAILY)),
    ],
    "full": [
        check(10, "unit", "success"),
        check(11, "sim-5", "success"),
        check(12, "sim-6", "failure", "stopped after its hang guard"),
    ],
}


def answer(path: str) -> Any:
    if path.startswith("commits?"):
        return [{"sha": sha} for sha in RUNS]
    return {"check_runs": RUNS[path.split("/")[1]]}


class MasterResult(unittest.TestCase):
    def run_main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with (
            mock.patch.object(mr, "ask", answer),
            mock.patch.object(mr.sim_due, "stages", lambda: DAILY),
            contextlib.redirect_stdout(out),
        ):
            return mr.main(list(argv)), out.getvalue()

    def test_it_names_the_failed_tests_of_the_newest_quick_and_full_run(self) -> None:
        status, out = self.run_main()
        self.assertEqual(status, 1)
        self.assertIn("quick run of quick: 1 failure, 3 skipped, 1 success", out)
        self.assertEqual(out.count("tests/sim/test_a.py::test_x[1]"), 1)
        self.assertIn("full run of full: 1 failure, 2 success", out)
        self.assertIn("sim-6: no failed test named: sim-6 failure", out)
        self.assertNotIn("replaced", out)

    def test_one_commit_can_be_asked_for(self) -> None:
        status, out = self.run_main("quick")
        self.assertEqual(status, 1)
        self.assertNotIn("full run", out)


if __name__ == "__main__":
    unittest.main()
