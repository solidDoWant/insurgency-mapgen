#!/usr/bin/env python3
"""Tests scripts/ci/fast-lane.sh: what a pull request runs of each stage."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "fast-lane.sh"

# Fakes for the tools the scripts call: `python3` answers the test selection, the cache filter and the
# worker count; `uv` names the cache folder; `make` and `curl` report that they ran.
FAKE_PYTHON = """\
case "$*" in
  *select_tests*) printf '%s\\n' "$SELECTION" ;;
  *"result_cache filter"*) shift 4; if [ -z "$CACHED" ]; then printf "%s\\n" "$@"; fi ;;
  *"result_cache workers"*) echo 3 ;;
  *) echo "python3 $*" ;;
esac
"""


def run(stage: str, *, selection: str = "tests/ci", cached: bool = False) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, SELECTION=selection, CACHED="1" if cached else "")
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in (
            ("python3", FAKE_PYTHON),
            ("uv", 'echo "$TMPDIR_FAKE"'),
            ("make", 'echo "MAKE $* WORKERS=$PYTEST_WORKERS"'),
            ("curl", 'echo "CURL-CALLED"'),
        ):
            fake = pathlib.Path(tmp) / name
            fake.write_text(f"#!/bin/sh\n{body}\n")
            fake.chmod(0o755)
        env["TMPDIR_FAKE"] = tmp
        env["PATH"] = tmp + os.pathsep + env["PATH"]
        return subprocess.run(
            [str(SCRIPT), stage, "echo", "FULL-RAN"], env=env, capture_output=True, text=True, cwd=SCRIPT.parents[2]
        )


class FastLane(unittest.TestCase):
    def test_a_stage_that_exists_for_size_is_skipped(self) -> None:
        for stage in (
            "sim",
            "sim-2",
            "sim-3",
            "sim-4",
            "sim-5",
            "sim-slow",
            "sim-slow-2",
            "sim-pipeline",
            "solve",
            "scripts",
        ):
            result = run(stage)
            self.assertEqual(result.returncode, 0)
            self.assertNotIn("FULL-RAN", result.stdout)
            self.assertNotIn("MAKE", result.stdout)

    def test_no_label_gives_a_full_run_and_the_github_api_is_not_asked(self) -> None:
        result = run("unit")
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertNotIn("CURL-CALLED", result.stdout)
        self.assertNotIn("ci:full", SCRIPT.read_text().replace("no label", ""))

    def test_unit_runs_only_the_selected_tests(self) -> None:
        result = run("unit", selection="tests/ci\ntests/a.py")
        self.assertIn("MAKE test-selected-py TESTS=tests/ci tests/a.py", result.stdout)

    def test_unit_gets_the_workers_the_selection_needs(self) -> None:
        self.assertIn("WORKERS=3", run("unit").stdout)

    def test_unit_runs_nothing_when_every_selected_file_already_passed(self) -> None:
        result = run("unit", selection="tests/a.py", cached=True)
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("MAKE", result.stdout)
        self.assertIn("nothing to run", result.stdout)


if __name__ == "__main__":
    unittest.main()
