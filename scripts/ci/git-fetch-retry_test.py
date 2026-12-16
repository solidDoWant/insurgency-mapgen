#!/usr/bin/env python3
"""Tests scripts/ci/git-fetch-retry.sh with a fake git that fails a set number of times."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "git-fetch-retry.sh"


class GitFetchRetry(unittest.TestCase):
    def run_with_failures(self, failures: int) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = pathlib.Path(tmp.name)
        log = base / "calls"
        fake = base / "git"
        fake.write_text(f'#!/bin/sh\necho "$*" >> {log}\n[ "$(wc -l < {log})" -gt {failures} ] && exit 0\nexit 128\n')
        fake.chmod(0o755)
        env = {**os.environ, "PATH": f"{base}:{os.environ['PATH']}", "GIT_FETCH_PAUSES": "0 0"}
        result = subprocess.run(["sh", str(SCRIPT), "--quiet", "origin"], env=env, capture_output=True, text=True)
        return result, log.read_text().splitlines()

    def test_success_runs_once_with_a_low_speed_timeout(self) -> None:
        result, calls = self.run_with_failures(0)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(calls, ["-c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 fetch --quiet origin"])

    def test_two_failures_are_retried(self) -> None:
        result, calls = self.run_with_failures(2)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len(calls), 3)

    def test_three_failures_fail_with_the_git_status(self) -> None:
        result, calls = self.run_with_failures(3)
        self.assertEqual(result.returncode, 128)
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
