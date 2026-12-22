#!/usr/bin/env python3
"""Tests scripts/ci/run-red.py against a throwaway repository and a local stand-in for the GitHub API."""

import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "run-red.py"
OLD = "tests/sim/test_a.py::test_old"
NEW = "tests/sim/test_a.py::test_new"


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def stage(name: str, conclusion: str, text: str = "") -> dict:
    return {"id": 1, "name": f"stage: {name}", "conclusion": conclusion, "output": {"title": name, "text": text}}


def failed(name: str, *tests: str) -> dict:
    return stage(name, "failure", "".join(f"FAILED {t} - assert 0\n" for t in tests))


ENDED_EARLY = stage("sim-2", "skipped", "stopped: a new test failure and 0123456789ab waits")


class RunRed(unittest.TestCase):
    def ask(
        self,
        logs: dict[str, str],
        history: list[list[dict]],
        *,
        newer: bool = True,
        status: int = 200,
    ) -> subprocess.CompletedProcess[str]:
        """Ask on the commit after those of `history` (their check runs, newest first)."""
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            origin, repo, out = base / "origin", base / "repo", base / "out"
            origin.mkdir()
            out.mkdir()
            git(origin, "init", "-q", "-b", "master")
            for i in range(len(history) + 1):
                git(origin, "commit", "-q", "--allow-empty", "-m", str(i))
            subprocess.run(["git", "clone", "-q", str(origin), str(repo)], check=True)
            if newer:
                git(origin, "commit", "-q", "--allow-empty", "-m", "newer")
            shas = git(repo, "rev-list", "HEAD").split()[1:]
            runs_of = dict(zip(shas, history, strict=True))
            for name, text in logs.items():
                (out / f"{name}.log").write_text(text)

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    self.send_response(status)
                    self.end_headers()
                    sha = self.path.split("/commits/")[1].split("/")[0]
                    self.wfile.write(json.dumps({"check_runs": runs_of[sha]}).encode())

                def log_message(self, *args: object) -> None:
                    pass

            server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                return subprocess.run(
                    [sys.executable, str(SCRIPT)],
                    cwd=repo,
                    env={
                        **os.environ,
                        "CI_FAILED_STAGES": " ".join(logs),
                        "CI_STAGE_LOGS": str(out),
                        "MASTER_LANE_API": f"http://127.0.0.1:{server.server_port}",
                    },
                    capture_output=True,
                    text=True,
                )
            finally:
                server.shutdown()
                server.server_close()

    GREEN = [stage("sim", "success"), stage("unit", "success")]

    def ends(self, result: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"^a new test failure and [0-9a-f]{12} waits\n$")

    def goes_on(self, result: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr)

    def test_a_new_failure_ends_the_run_when_a_newer_commit_waits(self) -> None:
        self.ends(self.ask({"sim": f"FAILED {NEW}\n"}, [self.GREEN]))

    def test_a_run_of_the_newest_commit_goes_on(self) -> None:
        self.goes_on(self.ask({"sim": f"FAILED {NEW}\n"}, [self.GREEN], newer=False))

    def test_a_test_that_was_red_before_does_not_end_the_run(self) -> None:
        self.goes_on(self.ask({"sim": f"FAILED {OLD}\n"}, [[failed("sim", OLD)]]))

    def test_a_new_failure_beside_an_old_one_ends_the_run(self) -> None:
        self.ends(self.ask({"sim": f"FAILED {OLD}\nFAILED {NEW}\n"}, [[failed("sim", OLD)]]))

    def test_a_red_test_that_moved_to_another_stage_is_not_new(self) -> None:
        self.goes_on(self.ask({"sim-3": f"FAILED {OLD}\n"}, [[failed("sim", OLD), stage("sim-3", "success")]]))

    def test_a_red_test_is_found_below_a_run_that_did_not_reach_its_stage(self) -> None:
        history = [[], [stage("unit", "success"), stage("sim", "skipped")], [failed("sim", OLD)]]
        self.goes_on(self.ask({"sim": f"FAILED {OLD}\n"}, history))

    def test_other_stages_do_not_end_the_run(self) -> None:
        log = "FAILED tests/ci/test_x.py::test_x\n"
        self.goes_on(self.ask({"scripts": log, "perf": log, "lint": log}, [self.GREEN]))

    def test_a_stopped_or_killed_stage_does_not_end_the_run(self) -> None:
        for line in ("sim stage stopped after its hang guard of 1800 s", "::: a process was killed or crashed"):
            self.goes_on(self.ask({"sim": f"FAILED {NEW}\n{line}\n"}, [self.GREEN]))

    def test_after_two_runs_that_ended_early_the_next_goes_on(self) -> None:
        early = [failed("unit", OLD), ENDED_EARLY]
        self.ends(self.ask({"sim": f"FAILED {NEW}\n"}, [early, self.GREEN]))
        self.goes_on(self.ask({"sim": f"FAILED {NEW}\n"}, [early, [], early, self.GREEN]))

    def test_the_run_goes_on_when_the_api_does_not_answer_or_no_run_is_known(self) -> None:
        self.goes_on(self.ask({"sim": f"FAILED {NEW}\n"}, [self.GREEN], status=500))
        self.goes_on(self.ask({"sim": f"FAILED {NEW}\n"}, [[]]))


if __name__ == "__main__":
    unittest.main()
