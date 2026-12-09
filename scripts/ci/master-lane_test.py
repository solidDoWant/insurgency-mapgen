#!/usr/bin/env python3
"""Tests scripts/ci/master-lane.sh against throwaway git repositories with fake `curl` and test selection."""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "master-lane.sh"
CHECK = "Tekton CI / insurgency-mapgen-push-"


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def run(
    stage: str, commits: int, *, selection: str, conclusion: str | None = "success", curl_fails: bool = False
) -> subprocess.CompletedProcess[str]:
    """Runs the script for stage `unit` or `sim` on a repo with `commits` commits; `selection` is the selector's output."""
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp)
        repo = base / "repo"
        repo.mkdir()
        git(repo, "init", "-q", "-b", "master")
        for i in range(commits):
            (repo / "f").write_text(str(i))
            git(repo, "add", "f")
            git(repo, "commit", "-q", "-m", str(i))
        bin_dir = base / "bin"
        bin_dir.mkdir()
        runs = [] if conclusion is None else [{"name": CHECK, "conclusion": conclusion}]
        fakes = {
            "curl": "exit 1" if curl_fails else f"echo '{json.dumps({'check_runs': runs})}'",
            "python3": f'case "$*" in *select_tests*) printf "%s\\n" "$SELECTION" ;; *) exec {sys.executable} "$@" ;; esac',
            "make": 'echo "FULL-RAN $*"',
            "cached-tests.sh": 'echo "CACHED-RAN $*"',
        }
        for name, body in fakes.items():
            f = bin_dir / name
            f.write_text(f"#!/bin/sh\n{body}\n")
            f.chmod(0o755)
        scripts = repo / "scripts" / "ci"
        scripts.mkdir(parents=True)
        shutil.copy(SCRIPT, scripts / "master-lane.sh")
        shutil.copy(bin_dir / "cached-tests.sh", scripts / "cached-tests.sh")
        env = dict(os.environ, SELECTION=selection, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        return subprocess.run(
            [str(scripts / "master-lane.sh"), stage, *(["make", "test-x"] if stage != "unit" else ["cached-tests.sh"])],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
        )


class MasterLane(unittest.TestCase):
    def check(self, stage: str, commits: int, **kw: object) -> subprocess.CompletedProcess[str]:
        return run(stage, commits, **kw)  # type: ignore[arg-type]

    def test_every_fourth_commit_runs_the_stage_in_full(self) -> None:
        result = self.check("sim", 8, selection="selective")
        self.assertIn("FULL-RAN test-x", result.stdout)
        self.assertNotIn("fast-lane: selective", result.stdout)

    def test_a_selective_stage_that_no_change_reaches_is_skipped_and_marked(self) -> None:
        result = self.check("sim", 7, selection="selective")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertRegex(result.stdout, r"::: fast-lane: selective since [0-9a-f]{40}\n$")

    def test_a_split_stage_with_a_reached_test_runs_in_full_without_the_marker(self) -> None:
        result = self.check("sim", 7, selection="selective\ntests/sim/test_a.py")
        self.assertIn("FULL-RAN test-x", result.stdout)
        self.assertNotIn("fast-lane: selective", result.stdout)

    def test_the_unit_stage_runs_only_the_selected_files_and_is_marked(self) -> None:
        result = self.check("unit", 7, selection="selective\ntests/ci\ntests/a.py")
        self.assertIn("CACHED-RAN tests/ci tests/a.py", result.stdout)
        self.assertIn("::: fast-lane: selective since", result.stdout)

    def test_a_change_that_forces_a_full_run_runs_the_stage_in_full(self) -> None:
        result = self.check("sim", 7, selection="full")
        self.assertIn("FULL-RAN test-x", result.stdout)
        self.assertNotIn("fast-lane: selective", result.stdout)

    def test_a_base_without_a_green_run_runs_in_full(self) -> None:
        for conclusion in ("failure", "cancelled", None):
            with self.subTest(conclusion=conclusion):
                result = self.check("sim", 7, selection="selective", conclusion=conclusion)
                self.assertIn("FULL-RAN test-x", result.stdout)
                self.assertIn("is not green", result.stdout)

    def test_an_unanswered_api_runs_in_full(self) -> None:
        result = self.check("sim", 7, selection="selective", curl_fails=True)
        self.assertIn("FULL-RAN test-x", result.stdout)


if __name__ == "__main__":
    unittest.main()
