#!/usr/bin/env python3
"""Tests scripts/ci/fast-lane.sh: which stages a pull request runs in full."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "fast-lane.sh"


def run(stage: str, labels: str | None, path: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "TEST_GUARD_PR_LABELS"}
    if path:
        env["PATH"] = path + os.pathsep + env["PATH"]
    if labels is not None:
        env["TEST_GUARD_PR_LABELS"] = labels
    return subprocess.run(
        [str(SCRIPT), stage, "echo", "FULL-RAN"], env=env, capture_output=True, text=True, cwd=SCRIPT.parents[2]
    )


class FastLane(unittest.TestCase):
    def test_a_slow_stage_is_skipped_without_the_full_label(self) -> None:
        for stage in ("sim", "sim-slow", "solve", "scripts"):
            result = run(stage, "enhancement")
            self.assertEqual(result.returncode, 0)
            self.assertNotIn("FULL-RAN", result.stdout)

    def test_the_full_label_runs_the_whole_stage(self) -> None:
        for stage in ("unit", "sim", "scripts"):
            self.assertIn("FULL-RAN", run(stage, "bug, ci:full ").stdout)

    def test_a_label_that_only_contains_the_name_does_not_count(self) -> None:
        self.assertNotIn("FULL-RAN", run("sim", "ci:full-not,xci:full").stdout)

    def test_unknown_labels_run_the_whole_stage(self) -> None:
        result = run("sim", None)
        self.assertIn("FULL-RAN", result.stdout)

    def test_unit_without_the_label_runs_the_selected_tests_not_the_full_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = pathlib.Path(tmp) / "make"
            fake.write_text('#!/bin/sh\necho "MAKE $*"\n')
            fake.chmod(0o755)
            result = run("unit", "", tmp)
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertRegex(result.stdout, r"MAKE test-selected-py TESTS=.*tests/ci")


if __name__ == "__main__":
    unittest.main()
