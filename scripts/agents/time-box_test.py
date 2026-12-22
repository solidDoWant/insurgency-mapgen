#!/usr/bin/env python3
"""Tests for time-box.py. Run: python3 scripts/agents/time-box_test.py"""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("time-box.py")


class TimeBox(unittest.TestCase):
    def ask(self, minutes_ago: int, runs: str = "", box: int = 45) -> str:
        now = int(time.time())
        with tempfile.TemporaryDirectory() as tmp:
            times = Path(tmp) / "times"
            if runs:
                times.write_text(runs.format(**{f"m{m}": now - 60 * m for m in range(200)}))
            env = {**os.environ, "MAPGEN_TIME_BOX": f"{now - 60 * minutes_ago} {box}", "MAPGEN_RUN_TIMES": str(times)}
            return subprocess.run([sys.executable, SCRIPT], env=env, capture_output=True, text=True, check=True).stdout

    def test_without_runs_the_box_ends_after_its_minutes(self):
        self.assertIn("Time box: 15 minutes left", self.ask(30))
        self.assertIn("The time box is over. 46 minutes since the start, 0 of them", self.ask(46))

    def test_runs_do_not_count_and_overlapping_runs_count_once(self):
        runs = "1 {m40}\n2 {m30}\n1 {m40} {m20}\n2 {m30} {m10}\n"
        self.assertIn("Time box: 15 minutes left", self.ask(60, runs))
        self.assertIn("60 minutes since the start, 30 of them", self.ask(60, runs))

    def test_a_run_that_goes_on_does_not_count_and_a_dead_one_does(self):
        self.assertIn("Time box: 35 minutes left", self.ask(50, f"{os.getpid()} {{m40}}\n"))
        self.assertIn("The time box is over.", self.ask(50, "999999999 {m40}\n"))

    def test_the_session_ends_after_twice_the_box(self):
        runs = f"{os.getpid()} {{m85}}\n"
        self.assertIn("Time box: 3 minutes left", self.ask(87, runs))
        self.assertIn("The time box is over.", self.ask(91, f"{os.getpid()} {{m90}}\n"))

    def test_a_session_without_a_box(self):
        env = {k: v for k, v in os.environ.items() if k != "MAPGEN_TIME_BOX"}
        self.assertEqual(subprocess.run([sys.executable, SCRIPT], env=env, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
