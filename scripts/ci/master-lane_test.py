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
CHECK = "Tekton CI / insurgency-mapgen-push-"


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def serve(body: bytes, status: int) -> http.server.HTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run(
    stage: str,
    commits: int,
    *,
    selection: str,
    conclusion: str | None = "success",
    curl_fails: bool = False,
    shallow: bool = False,
    stages: list[dict] | None = None,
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
        runs += stages or []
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
        scripts = repo / "scripts" / "ci"
        scripts.mkdir(parents=True)
        shutil.copy(SCRIPT, scripts / "master-lane.sh")
        shutil.copy(bin_dir / "cached-tests.sh", scripts / "cached-tests.sh")
        shutil.copy(SCRIPT.parent / "git-fetch-retry.sh", scripts / "git-fetch-retry.sh")
        server = serve(b"" if curl_fails else json.dumps({"check_runs": runs}).encode(), 500 if curl_fails else 200)
        env = dict(
            os.environ,
            SELECTION=selection,
            PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            MASTER_LANE_API=f"http://127.0.0.1:{server.server_port}",
        )
        try:
            return _run(scripts, stage, repo, env)
        finally:
            server.shutdown()
            server.server_close()


def _run(
    scripts: pathlib.Path, stage: str, repo: pathlib.Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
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

    def test_a_base_whose_run_was_superseded_runs_in_full(self) -> None:
        skipped = {"conclusion": "skipped", "output": {"summary": "superseded: newer commit is master's head"}}
        stages = [{"name": f"stage: {n}", **skipped} for n in ("unit", "sim")]
        result = self.check("sim", 7, selection="selective", stages=stages)
        self.assertIn("FULL-RAN test-x", result.stdout)
        self.assertRegex(result.stdout, r"the run of [0-9a-f]{12} was superseded")

    def test_a_base_with_one_stage_that_ran_keeps_the_selection(self) -> None:
        skipped = {"conclusion": "skipped", "output": {"summary": "superseded: newer"}}
        stages = [{"name": "stage: unit", **skipped}, {"name": "stage: sim", "conclusion": "success"}]
        result = self.check("sim", 7, selection="selective", stages=stages)
        self.assertNotIn("FULL-RAN", result.stdout)

    def test_an_unanswered_api_runs_in_full(self) -> None:
        result = self.check("sim", 7, selection="selective", curl_fails=True)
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
