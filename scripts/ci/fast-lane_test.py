#!/usr/bin/env python3
"""Tests scripts/ci/fast-lane.sh: what a pull request runs of each stage."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "fast-lane.sh"

# Fakes for the tools the scripts call: `python3` answers the test selection, the cache filter, the
# worker count and the memory plan of the files; `uv` names the cache folder; `make` and `curl` report that they ran.
FAKE_PYTHON = """\
case "$*" in
  *select_tests*) printf '%s\\n' "$SELECTION" ;;
  *"result_cache filter"*) shift 4; if [ -z "$CACHED" ]; then printf "%s\\n" "$@"; fi ;;
  *"result_cache workers"*) echo 3 ;;
  *"file_peaks plan"*) printf '%s' "$PEAK_PLAN" ;;
  *) echo "python3 $*" ;;
esac
"""


SHOW_ENV = ("sh", "-c", 'echo ENV $PYTEST_WORKERS $PYTEST_DIST "$TESTS"')
SHOW_PLAN = ("sh", "-c", 'echo "PLAN ${MEMORY_EXPECTED_MIB:-none}"')


def run(
    stage: str,
    *,
    selection: str = "tests/ci",
    cached: bool = False,
    workers: str = "3",
    command: tuple[str, ...] = ("echo", "FULL-RAN"),
    plan: dict[str, str] | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, SELECTION=selection, CACHED="1" if cached else "", PYTEST_WORKERS=workers)
    for name in ("CI_SHARED_DIR", "MEMORY_GATE_PLAN", "MEMORY_EXPECTED_MIB", "PEAK_PLAN"):
        env.pop(name, None)
    env.update(extra_env or {})
    with tempfile.TemporaryDirectory() as tmp:
        if plan is not None:
            # The run's plan, as scripts/ci/prepare.sh leaves it in the shared folder.
            (pathlib.Path(tmp) / "shared" / "plan").mkdir(parents=True)
            for stage, files in plan.items():
                (pathlib.Path(tmp) / "shared" / "plan" / stage).write_text(files)
            env["CI_SHARED_DIR"] = str(pathlib.Path(tmp) / "shared")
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
            [str(SCRIPT), stage, *command], env=env, capture_output=True, text=True, cwd=SCRIPT.parents[2]
        )


class FastLane(unittest.TestCase):
    def test_the_scripts_stage_no_change_reaches_is_skipped(self) -> None:
        result = run("scripts", selection="")
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertNotIn("MAKE", result.stdout)
        self.assertIn("skipped", result.stdout)

    def test_the_scripts_stage_runs_the_reached_test_as_a_program_and_keeps_its_failure(self) -> None:
        for status in (0, 1):
            with tempfile.TemporaryDirectory(dir=SCRIPT.parents[2]) as tmp:
                test = pathlib.Path(tmp) / "fake_test.sh"
                test.write_text(f"#!/bin/sh\necho SCRIPT-RAN\nexit {status}\n")
                test.chmod(0o755)
                result = run("scripts", selection=str(test.relative_to(SCRIPT.parents[2])))
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertIn("SCRIPT-RAN", result.stdout)
            self.assertNotIn("FULL-RAN", result.stdout)

    def test_a_split_stage_no_change_reaches_is_skipped(self) -> None:
        for stage in ("sim", "sim-2", "sim-4", "solve", "sim-pipeline"):
            result = run(stage, selection="", command=SHOW_ENV)
            self.assertEqual(result.returncode, 0)
            self.assertNotIn("ENV", result.stdout)
            self.assertNotIn("FULL-RAN", result.stdout)
            self.assertNotIn("MAKE", result.stdout)
            self.assertIn("skipped", result.stdout)

    def test_a_split_stage_runs_only_the_test_files_that_reach_a_change(self) -> None:
        files = "tests/sim/test_a.py\ntests/sim/test_b.py"
        result = run("sim-4", selection=files, command=SHOW_ENV)
        self.assertIn("ENV 2 loadgroup tests/sim/test_a.py tests/sim/test_b.py", result.stdout)

    def test_a_split_stage_keeps_to_the_workers_of_its_memory_plan(self) -> None:
        files = "\n".join(f"tests/sim/test_{c}.py" for c in "abcde")
        self.assertIn("ENV 3 ", run("sim", selection=files, workers="3", command=SHOW_ENV).stdout)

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

    def test_a_stage_reads_the_run_plan_instead_of_selecting_again(self) -> None:
        result = run(
            "sim-4", selection="tests/sim/test_wrong.py", plan={"sim-4": "tests/sim/test_a.py\n"}, command=SHOW_ENV
        )
        self.assertIn("ENV 1 loadgroup tests/sim/test_a.py", result.stdout)
        unit = run("unit", selection="tests/wrong.py", plan={"unit": "tests/ci\ntests/a.py\n"})
        self.assertIn("MAKE test-selected-py TESTS=tests/ci tests/a.py", unit.stdout)

    def test_an_empty_plan_skips_the_stage(self) -> None:
        result = run("sim-2", selection="tests/sim/test_wrong.py", plan={"sim-2": ""}, command=SHOW_ENV)
        self.assertNotIn("ENV", result.stdout)
        self.assertIn("skipped", result.stdout)

    def test_a_stage_with_no_plan_file_selects_its_own_tests(self) -> None:
        result = run("sim-4", selection="tests/sim/test_b.py", plan={}, command=SHOW_ENV)
        self.assertIn("ENV 1 loadgroup tests/sim/test_b.py", result.stdout)

    def test_a_pull_request_split_stage_plans_the_measured_peaks_of_its_files(self) -> None:
        pr = {"MEMORY_GATE_PLAN": "pull-request", "PEAK_PLAN": "1152"}
        result = run("sim-4", selection="tests/sim/test_a.py", extra_env=pr, command=SHOW_PLAN)
        self.assertIn("PLAN 1152", result.stdout)
        self.assertIn("sim-4 plans 1152 MiB", result.stdout)

    def test_a_file_with_no_measured_peak_leaves_the_stage_plan(self) -> None:
        pr = {"MEMORY_GATE_PLAN": "pull-request", "PEAK_PLAN": ""}
        self.assertIn(
            "PLAN none", run("sim-4", selection="tests/sim/test_a.py", extra_env=pr, command=SHOW_PLAN).stdout
        )

    def test_a_push_run_does_not_plan_from_the_files(self) -> None:
        result = run("sim-4", selection="tests/sim/test_a.py", extra_env={"PEAK_PLAN": "1152"}, command=SHOW_PLAN)
        self.assertIn("PLAN none", result.stdout)


if __name__ == "__main__":
    unittest.main()
