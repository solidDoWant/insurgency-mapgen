#!/usr/bin/env python3
"""Tests scripts/ci/run-superseded.sh against throwaway git repositories, that scripts/ci/prepare.sh asks."""

import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "scripts" / "ci" / "run-superseded.sh"


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class RunSuperseded(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = pathlib.Path(tmp.name)
        self.origin = base / "origin"
        self.origin.mkdir()
        git(self.origin, "init", "-q", "-b", "master")
        self.first = self.commit("a", "1")
        self.clone = base / "clone"
        subprocess.run(
            ["git", "clone", "-q", "--depth=1", f"file://{self.origin}", str(self.clone)],
            check=True,
            capture_output=True,
        )

    def commit(self, path: str, text: str) -> str:
        (self.origin / path).write_text(text)
        git(self.origin, "add", path)
        git(self.origin, "commit", "-q", "-m", path)
        return git(self.origin, "rev-parse", "HEAD")

    def run_check(self, rev: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["sh", str(SCRIPT), rev or self.first], cwd=self.clone, capture_output=True, text=True)

    def test_head_equal_to_the_revision_runs(self) -> None:
        self.assertEqual(self.run_check().returncode, 1)

    def test_moved_head_is_superseded_whatever_it_changed(self) -> None:
        newer = self.commit("README.md", "2")
        result = self.run_check()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), f"superseded by {newer[:12]}")

    def test_fetch_failure_runs(self) -> None:
        self.commit("b", "2")
        git(self.clone, "remote", "set-url", "origin", "file:///nonexistent")
        self.assertEqual(self.run_check().returncode, 1)


class CiConfig(unittest.TestCase):
    def test_no_rule_for_every_push_run_can_skip_the_daily_one(self) -> None:
        self.assertNotIn("superseded-check:", (ROOT / "ci.yaml").read_text())
        self.assertIn("run-superseded.sh", (ROOT / "scripts/ci/prepare.sh").read_text())


if __name__ == "__main__":
    unittest.main()
