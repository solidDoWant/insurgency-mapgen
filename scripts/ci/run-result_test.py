#!/usr/bin/env python3
"""The two results of a push run: `quick` and `daily` (scripts/ci/run-result.py)."""

import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("run-result.py")
LOG = """\
jax compiles: 10 cache hits, 7 cache misses, 9 backend compiles or cache loads taking 61.6 s
FAILED tests/sim/test_a.py::test_x[1] - assert 1 == 2
FAILED tests/sim/test_a.py::test_x[1] - assert 1 == 2
::: stage-table: sim-5 wall 700 s, cpu 650 s, peak 2000 MiB, queued 100 s
"""


class RunResult(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out / "part-stages").write_text("sim-5\nsim-6\n")
        self.stage("quick", None)
        self.stage("daily", None)

    def stage(self, name: str, status: str | None, log: str = "") -> None:
        (self.out / f"{name}.start").write_text("1\n")
        (self.out / f"{name}.log").write_text(log)
        if status is not None:
            (self.out / f"{name}.exit").write_text(f"{status}\n")

    def result(self, kind: str) -> tuple[int, str]:
        env = {
            **os.environ,
            "STAGE_TABLE_FILE": str(self.out / f"{kind}.table"),
            "CI_SHARED_DIR": str(self.out),
            "RUN_RESULT_SETTLE": "0",
            "RUN_RESULT_POLL": "0.05",
        }
        done = subprocess.run([str(SCRIPT), kind], env=env, capture_output=True, text=True, timeout=30)
        return done.returncode, done.stdout

    def test_a_red_daily_stage_leaves_the_quick_result_green(self) -> None:
        self.stage("unit", "0")
        self.stage("sim-5", "1", LOG)
        self.stage("sim-6", "skipped")
        self.assertEqual(self.result("quick")[0], 0)
        status, out = self.result("daily")
        self.assertEqual(status, 1)
        self.assertRegex(out, r"sim-5 +FAILED STAGE +600 +650 +62 +7\n")
        self.assertRegex(out, r"sim-6 +not run ")
        self.assertEqual(out.count("\nFAILED tests/sim/test_a.py::test_x[1]\n"), 1)
        self.assertNotIn("unit", out)

    def test_the_daily_result_says_how_many_stages_were_played(self) -> None:
        self.stage("sim-5", "0")
        self.stage("sim-6", "skipped")
        self.stage("sim-7", "skipped")  # not in this run's part
        code, out = self.result("daily")
        self.assertEqual((code, out.splitlines()[-1]), (0, "this run played 1 of 3 daily stages"))
        self.assertFalse((self.out / "daily.ended-early").exists())

    def test_a_daily_run_that_played_nothing_is_skipped_and_not_passed(self) -> None:
        self.stage("sim-5", "skipped")
        self.stage("sim-6", "skipped")
        self.assertEqual(self.result("daily")[0], 75)
        self.assertEqual((self.out / "daily.ended-early").read_text(), "this run played 0 of 2 daily stages\n")

    def test_a_stopped_stage_names_the_files_it_did_not_run(self) -> None:
        log = "NOT RUN tests/sim/test_b.py: 87 of 130 tests\nsim-2 stage stopped after its hang guard of 1800 s\n"
        self.stage("sim-2", "124", log)
        code, out = self.result("quick")
        self.assertEqual(code, 1)
        self.assertIn("INCOMPLETE: stage sim-2 was stopped", out)
        self.assertIn(log, out)

    def test_it_waits_for_its_stages_and_not_for_the_others(self) -> None:
        self.stage("unit", None)
        self.stage("sim-5", None)
        timer = threading.Timer(1, lambda: (self.out / "unit.exit").write_text("2\n"))
        timer.start()
        started = time.monotonic()
        status, out = self.result("quick")
        self.assertGreater(time.monotonic() - started, 0.9)
        self.assertEqual(status, 1)
        self.assertIn("stage unit failed, and its log names no test", out)


if __name__ == "__main__":
    unittest.main()
