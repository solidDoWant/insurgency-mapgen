#!/usr/bin/env python3
"""Tests scripts/ci/master-lane.sh against throwaway git repositories with a local stand-in for the GitHub API and fake test selection.

`flock` and `curl` are stubs that fail, because the CI image has neither."""

import http.server
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "master-lane.sh"
PASSED = [
    {"id": 1, "name": "stage: unit", "conclusion": "success"},
    {"id": 2, "name": "stage: sim", "conclusion": "success"},
]


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class Api:
    """A local stand-in for GitHub's check-runs API: the check runs of each commit, and the commits it was asked for."""

    def __init__(self, runs_of: dict[str, list[dict]], status: int = 200) -> None:
        self.asked: list[str] = []
        api = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                sha = self.path.split("/commits/")[1].split("/")[0]
                api.asked.append(sha)
                self.send_response(status)
                self.end_headers()
                if status == 200:
                    self.wfile.write(json.dumps({"check_runs": runs_of.get(sha, [])}).encode())

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Repo:
    """A master branch of `commits` commits with the fakes master-lane.sh calls. `checks[i]` are the check runs of
    commit i (0 is the oldest); a commit not in it has every stage passed."""

    def __init__(self, base: pathlib.Path, commits: int, *, shallow: bool = False) -> None:
        repo = base / "repo"
        repo.mkdir()
        git(repo, "init", "-q", "-b", "master")
        for i in range(commits):
            (repo / "f").write_text(str(i))
            git(repo, "add", "f")
            git(repo, "commit", "-q", "-m", str(i))
        self.shas = git(repo, "rev-list", "--reverse", "HEAD").split()
        bin_dir = base / "bin"
        bin_dir.mkdir()
        fakes = {
            "curl": 'echo "curl: command not found" >&2; exit 127',
            "flock": 'echo "flock: command not found" >&2; exit 127',
            "python3": f'case "$*" in *select_tests*) printf "%s\\n" "$SELECTION" ;; *) exec {sys.executable} "$@" ;; esac',
            "make": 'echo "FULL-RAN $*"',
            "cached-tests.sh": 'echo "CACHED-RAN $*"',
        }
        for name, body in fakes.items():
            f = bin_dir / name
            f.write_text(f"#!/bin/sh\n{body}\n")
            f.chmod(0o755)
        if shallow:
            repo = base / "clone"
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{base / 'repo'}", str(repo)], check=True)
        self.scripts = repo / "scripts" / "ci"
        self.scripts.mkdir(parents=True)
        shutil.copy(SCRIPT, self.scripts / "master-lane.sh")
        shutil.copy(bin_dir / "cached-tests.sh", self.scripts / "cached-tests.sh")
        shutil.copy(SCRIPT.parent / "git-fetch-retry.sh", self.scripts / "git-fetch-retry.sh")
        self.repo = repo
        self.path = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"

    def run(self, stage: str, selection: str, api: Api, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                str(self.scripts / "master-lane.sh"),
                stage,
                *(["make", "test-x"] if stage != "unit" else ["cached-tests.sh"]),
            ],
            cwd=self.repo,
            env=dict(
                os.environ,
                SELECTION=selection,
                PATH=self.path,
                MASTER_LANE_API=f"http://127.0.0.1:{api.server.server_port}",
                **env,
            ),
            capture_output=True,
            text=True,
        )


def run(
    stage: str,
    commits: int,
    *,
    selection: str,
    checks: dict[int, list[dict]] | None = None,
    status: int = 200,
    shallow: bool = False,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Runs the script for `stage` on a fresh repository; returns its result and the commits' SHAs, oldest first."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Repo(pathlib.Path(tmp), commits, shallow=shallow)
        runs_of = {sha: (checks or {}).get(i, PASSED) for i, sha in enumerate(repo.shas)}
        api = Api(runs_of, status)
        try:
            return repo.run(stage, selection, api), repo.shas
        finally:
            api.close()


class MasterLane(unittest.TestCase):
    def check(self, stage: str, commits: int, **kw: object) -> subprocess.CompletedProcess[str]:
        return run(stage, commits, **kw)[0]  # type: ignore[arg-type]

    def test_every_fourth_commit_runs_the_stage_in_full(self) -> None:
        result = self.check("sim", 8, selection="selective")
        self.assertIn("FULL-RAN test-x", result.stdout)
        self.assertNotIn("fast-lane: selective", result.stdout)

    def test_a_selective_stage_that_no_change_reaches_is_skipped_and_marked(self) -> None:
        result, shas = run("sim", 7, selection="selective")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("FULL-RAN", result.stdout)
        # The base is the newest commit below HEAD where the stage passed.
        self.assertTrue(result.stdout.endswith(f"::: fast-lane: selective since {shas[5]}\n"), result.stdout)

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

    def test_the_base_is_the_last_commit_where_the_stage_passed(self) -> None:
        # Commit 5: sim failed; 4: no stage check runs (cancelled, or superseded with every stage skipped).
        skipped = {"conclusion": "skipped", "output": {"summary": "superseded: newer commit is master's head"}}
        checks = {
            5: [{"id": 9, "name": "stage: sim", "conclusion": "failure"}],
            4: [{"id": 8, "name": "stage: sim", **skipped}],
        }
        result, shas = run("sim", 7, selection="selective", checks=checks)
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertTrue(result.stdout.endswith(f"since {shas[3]}\n"), result.stdout)

    def test_another_stage_failing_keeps_this_stage_selective(self) -> None:
        checks = {5: [{"id": 1, "name": "stage: unit", "conclusion": "failure"}, PASSED[1]]}
        result, shas = run("sim", 7, selection="selective", checks=checks)
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertTrue(result.stdout.endswith(f"since {shas[5]}\n"), result.stdout)

    def test_the_newest_check_run_of_a_stage_counts(self) -> None:
        again = [
            {"id": 1, "name": "stage: sim", "conclusion": "success"},
            {"id": 2, "name": "stage: sim", "conclusion": "failure"},
        ]
        result, shas = run("sim", 7, selection="selective", checks={5: again})
        self.assertTrue(result.stdout.endswith(f"since {shas[4]}\n"), result.stdout)

    def test_no_passing_run_in_the_lookback_runs_in_full(self) -> None:
        result = self.check("sim", 7, selection="selective", checks=dict.fromkeys(range(7), []))
        self.assertIn("FULL-RAN test-x", result.stdout)
        self.assertIn("no run of sim passed in the last 20 commits", result.stdout)

    def test_the_stages_of_a_run_ask_the_api_once_per_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(pathlib.Path(tmp), 7)
            checks = {repo.shas[5]: [], repo.shas[4]: PASSED}
            api = Api(checks)
            try:
                for stage in ("sim", "unit", "sim"):
                    self.assertIn("selective since", repo.run(stage, "selective", api).stdout)
            finally:
                api.close()
        self.assertEqual(api.asked, [repo.shas[5], repo.shas[4]])

    def test_an_unanswered_api_runs_in_full(self) -> None:
        result = self.check("sim", 7, selection="selective", status=500)
        self.assertIn("FULL-RAN test-x", result.stdout)
        self.assertIn("GitHub API did not answer: HTTPError", result.stdout)

    def test_a_shallow_clone_is_deepened_without_flock_or_curl(self) -> None:
        result = self.check("sim", 7, selection="selective", shallow=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("no full history", result.stdout)
        self.assertRegex(result.stdout, r"::: fast-lane: selective since [0-9a-f]{40}\n$")

    def test_a_failed_deepening_prints_the_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "r"
            repo.mkdir()
            git(repo, "init", "-q")
            (repo / "f").write_text("x")
            git(repo, "add", "f")
            git(repo, "commit", "-q", "-m", "x")
            (repo / ".git" / "shallow").write_text(git(repo, "rev-parse", "HEAD") + "\n")
            git(repo, "remote", "add", "origin", "file:///nonexistent")
            result = subprocess.run([str(SCRIPT), "sim", "true"], cwd=repo, capture_output=True, text=True)
        self.assertRegex(result.stdout, r"runs in full \(no full history: .*nonexistent")


if __name__ == "__main__":
    unittest.main()
