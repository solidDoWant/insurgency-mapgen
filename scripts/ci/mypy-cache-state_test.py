#!/usr/bin/env python3
"""Tests scripts/ci/mypy-cache-state.py on throwaway cache folders."""

import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPT = pathlib.Path(__file__).resolve().with_name("mypy-cache-state.py")


def state(cache: pathlib.Path) -> str:
    return subprocess.run([sys.executable, str(SCRIPT), str(cache)], check=True, capture_output=True, text=True).stdout


class MypyCacheState(unittest.TestCase):
    def test_a_missing_cache_is_reported_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("empty, mypy checks every file", state(pathlib.Path(tmp) / "mypy"))

    def test_a_cache_reports_its_size_and_the_age_of_its_newest_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = pathlib.Path(tmp) / "mypy" / "3.12"
            cache.mkdir(parents=True)
            (cache / "cache.0.db").write_bytes(b"x" * 2**20)
            old = cache / "cache.1.db"
            old.write_bytes(b"x" * 2**20)
            three_hours_ago = time.time() - 3 * 3600
            os.utime(old, (three_hours_ago, three_hours_ago))
            line = state(cache.parent)
            self.assertIn("2 MiB in 2 files", line)
            self.assertIn("(0.0 h ago)", line)


if __name__ == "__main__":
    unittest.main()
