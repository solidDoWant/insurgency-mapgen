#!/usr/bin/env python3
"""Tests scripts/ci/image-superseded.sh against throwaway git repositories, and the generated
image push runs that call it."""

import os
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "scripts" / "ci" / "image-superseded.sh"
RUNS = ROOT / ".tekton" / "images"


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class ImageSuperseded(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = pathlib.Path(tmp.name)
        self.origin = base / "origin"
        self.origin.mkdir()
        git(self.origin, "init", "-q", "-b", "master")
        self.first = self.commit("src/a.py", "1")
        self.clone = base / "clone"
        subprocess.run(
            ["git", "clone", "-q", "--depth=1", f"file://{self.origin}", str(self.clone)],
            check=True,
            capture_output=True,
        )

    def commit(self, path: str, text: str) -> str:
        file = self.origin / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        git(self.origin, "add", path)
        git(self.origin, "commit", "-q", "-m", path)
        return git(self.origin, "rev-parse", "HEAD")

    def run_check(self, rev: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(SCRIPT), rev or self.first, "src", "pyproject.toml"],
            cwd=self.clone,
            capture_output=True,
            text=True,
        )

    def test_master_not_moved_builds(self) -> None:
        self.assertEqual(self.run_check().returncode, 1)

    def test_newer_commit_on_inputs_is_superseded(self) -> None:
        newer = self.commit("src/b.py", "2")
        result = self.run_check()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), f"superseded by {newer[:12]}")

    def test_newer_commit_outside_inputs_builds(self) -> None:
        self.commit("README.md", "2")
        self.assertEqual(self.run_check().returncode, 1)

    def test_fetch_failure_builds(self) -> None:
        self.commit("src/b.py", "2")
        git(self.clone, "remote", "set-url", "origin", "file:///nonexistent")
        self.assertEqual(self.run_check().returncode, 1)

    def test_unknown_revision_builds(self) -> None:
        self.commit("src/b.py", "2")
        self.assertEqual(self.run_check("0" * 40).returncode, 1)


class GeneratedRuns(unittest.TestCase):
    def test_every_push_run_checks_first_with_its_own_inputs(self) -> None:
        for run in sorted(RUNS.glob("*-push.yaml")):
            text = run.read_text()
            image = run.name.removesuffix("-push.yaml")
            call = f'image-superseded.sh "$(params.revision)" images/{image} images/image.mk .tekton/images'
            self.assertIn(call, text, run.name)
            self.assertLess(text.index(call), text.index("make "), run.name)

    def test_pull_request_runs_do_not_check(self) -> None:
        for run in RUNS.glob("*-pull-request.yaml"):
            self.assertNotIn("superseded", run.read_text(), run.name)

    def test_builder_chart_publish_is_skipped_when_superseded(self) -> None:
        text = (RUNS / "builder-push.yaml").read_text()
        self.assertLess(text.index("touch .git/superseded"), text.index("-e .git/superseded"))
        self.assertIn("-e .git/superseded", text)
        self.assertLess(text.index("-e .git/superseded"), text.index("publish-chart-run.sh"))

    def test_builder_chart_publish_checks_again_before_publishing(self) -> None:
        text = (RUNS / "builder-push.yaml").read_text()
        recheck = text.rindex("image-superseded.sh")
        self.assertLess(text.index("-e .git/superseded"), recheck)
        self.assertLess(recheck, text.index("publish-chart-run.sh"))
        self.assertIn("src pyproject.toml uv.lock", text[recheck:])


class ForeignOwner(ImageSuperseded):
    def test_checkout_owned_by_another_user_is_still_checked(self) -> None:
        newer = self.commit("src/b.py", "2")
        result = subprocess.run(
            [str(SCRIPT), self.first, "src"],
            cwd=self.clone,
            capture_output=True,
            text=True,
            env={**os.environ, "GIT_TEST_ASSUME_DIFFERENT_OWNER": "1"},
        )
        self.assertEqual(result.stdout.strip(), f"superseded by {newer[:12]}")


if __name__ == "__main__":
    unittest.main()
