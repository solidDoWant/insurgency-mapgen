#!/usr/bin/env python3
"""Tests scripts/ci/prepare.sh: the run's shared environment and the pull request plan, built once."""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "prepare.sh"
PYTHON = shutil.which("python3") or "/usr/bin/python3"

# `uv sync` makes a venv whose python only logs its calls to compiles.log and exits
# with FAKE_COMPILE_EXIT (FAKE_UV_FAIL=1: the sync fails); `python3 -m tests.ci.select_tests --plan`
# writes FAKE_PLAN ("stage=file stage= ...") into the plan folder (FAKE_PLAN_FAIL=1: it fails); `--empty-stages` prints
# FAKE_EMPTY (the stages whose files are all paused); any other python3 call is the real one.
FAKE_UV = """\
case "$1" in
  cache) echo "$FAKE_CACHE" ;;
  sync)
    [ -z "$FAKE_UV_FAIL" ] || exit 1
    mkdir -p "$UV_PROJECT_ENVIRONMENT/bin" "$UV_PROJECT_ENVIRONMENT/lib"
    printf '#!/bin/sh\\necho "$*" >>"%s"\\nexit %s\\n' "$FAKE_COMPILES" "${FAKE_COMPILE_EXIT:-0}" >"$UV_PROJECT_ENVIRONMENT/bin/python"
    chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python" ;;
esac
"""
FAKE_PYTHON = f"""\
case "$*" in
  *"select_tests --plan"*)
    [ -z "$FAKE_PLAN_FAIL" ] || exit 1
    mkdir -p "$4"
    for entry in $FAKE_PLAN; do
      stage=${{entry%%=*}} file=${{entry#*=}}
      : >"$4/$stage"
      [ -z "$file" ] || echo "$file" >"$4/$stage"
    done ;;
  *"select_tests --empty-stages"*) printf '%s\n' $FAKE_EMPTY ;;
  *"tests.ci.sim_due"*)
    [ "$SIM_STAGES_PERIODIC" = 1 ] || exit 0
    echo "sim not due"
    [ -z "$FAKE_DUE_FAIL" ] ;;
  *) exec {PYTHON} "$@" ;;
esac
"""


def run(
    event: str, **fakes: str
) -> tuple[subprocess.CompletedProcess[str], pathlib.Path, tempfile.TemporaryDirectory[str]]:
    tmp = tempfile.TemporaryDirectory()
    result, shared = run_in(pathlib.Path(tmp.name), event, **fakes)
    return result, shared, tmp


def run_in(root: pathlib.Path, event: str, **fakes: str) -> tuple[subprocess.CompletedProcess[str], pathlib.Path]:
    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in (("uv", FAKE_UV), ("python3", FAKE_PYTHON)):
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}")
        (bin_dir / name).chmod(0o755)
    # Each run gets an empty shared folder; the cache stays, as the golden cache does.
    shared = root / "shared"
    shutil.rmtree(shared, ignore_errors=True)
    shared.mkdir()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "CI_SHARED_DIR": str(shared),
        "CI_EVENT": event,
        "FAKE_CACHE": str(root / "cache"),
        "FAKE_COMPILES": str(root / "compiles.log"),
        "FAKE_PLAN": "unit=tests/ci scripts= sim=tests/sim/test_a.py sim-2= solve=",
        "FAKE_UV_FAIL": "",
        "FAKE_PLAN_FAIL": "",
        "FAKE_EMPTY": "",
        "FAKE_DUE_FAIL": "",
        "SIM_STAGES_PERIODIC": "",
        "CI_PUSH_RUN": "",
        "RUN_SUPERSEDED": "false",
        **fakes,
    }
    result = subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    return result, shared


class Prepare(unittest.TestCase):
    def test_a_pull_request_gets_the_environment_and_skips_the_stages_with_nothing_to_run(self) -> None:
        result, shared, tmp = run("pull_request")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((shared / "venv.ready").is_file())
            self.assertEqual((shared / "plan" / "sim").read_text(), "tests/sim/test_a.py\n")
            skipped = [line.split(" ", 1) for line in (shared / "skip").read_text().splitlines()]
            self.assertEqual(
                sorted(stage for stage, _ in skipped), ["daily", "perf", "quick", "scripts", "sim-2", "solve"]
            )
            self.assertIn("sim-2 skipped: no test of it reaches the changed files", dict(skipped)["sim-2"])

    def test_a_pull_request_that_reaches_a_script_test_starts_the_scripts_stage(self) -> None:
        result, shared, tmp = run("pull_request", FAKE_PLAN="scripts=scripts/ci/memory-gate_test.py")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            skipped = [line.split(" ", 1)[0] for line in (shared / "skip").read_text().splitlines()]
            self.assertEqual(skipped, ["perf", "quick", "daily"])

    def test_a_push_builds_the_environment_and_plans_nothing(self) -> None:
        result, shared, tmp = run("push")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((shared / "venv.ready").is_file())
            self.assertFalse((shared / "plan").exists())
            self.assertFalse((shared / "skip").exists())

    def test_a_push_skips_the_stages_whose_test_files_are_all_paused(self) -> None:
        result, shared, tmp = run("push", FAKE_EMPTY="sim-slow-2 sim-slow-3")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((shared / "plan").exists())
            skipped = [line.split(" ", 1) for line in (shared / "skip").read_text().splitlines()]
            self.assertEqual([stage for stage, _ in skipped], ["sim-slow-2", "sim-slow-3"])
            self.assertIn("every test file of it is paused", dict(skipped)["sim-slow-2"])

    def test_a_quick_run_does_not_ask_which_daily_stages_are_due(self) -> None:
        result, shared, tmp = run("push", SIM_STAGES_PERIODIC="1")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((shared / "skip").exists())

    def test_a_replaced_quick_run_skips_every_stage_and_builds_nothing(self) -> None:
        result, shared, tmp = run("push", RUN_SUPERSEDED="echo superseded by abc for")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            skipped = dict(line.split(" ", 1) for line in (shared / "skip").read_text().splitlines())
            self.assertLessEqual({"quick", "lint", "unit", "sim", "sim-5", "trace-package"}, skipped.keys())
            self.assertTrue(all(note.startswith("superseded: superseded by abc") for note in skipped.values()))
            self.assertFalse((shared / "venv.ready").exists())

    def test_a_daily_run_and_a_pull_request_play_whatever_is_newer(self) -> None:
        for event, kind in (("push", "daily"), ("pull_request", "")):
            result, shared, tmp = run(event, CI_PUSH_RUN=kind, RUN_SUPERSEDED="echo superseded by abc for")
            with tmp:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((shared / "venv.ready").is_file())
                skip = shared / "skip"
                self.assertNotIn("superseded:", skip.read_text() if skip.exists() else "")

    def test_a_daily_run_skips_the_simulator_stages_that_are_not_due(self) -> None:
        result, shared, tmp = run("push", FAKE_EMPTY="sim-slow-2", SIM_STAGES_PERIODIC="1", CI_PUSH_RUN="daily")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            lines = (shared / "skip").read_text().splitlines()
            self.assertEqual([line.split(" ", 1)[0] for line in lines], ["sim-slow-2", "sim"])
            self.assertEqual(lines[1], "sim not due")

    def test_a_push_runs_the_simulator_stages_when_the_check_fails(self) -> None:
        result, shared, tmp = run("push", SIM_STAGES_PERIODIC="1", FAKE_DUE_FAIL="1", CI_PUSH_RUN="daily")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((shared / "skip").exists())

    def test_a_failed_plan_leaves_no_plan_and_skips_nothing(self) -> None:
        result, shared, tmp = run("pull_request", FAKE_PLAN_FAIL="1")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((shared / "plan").exists())
            self.assertFalse((shared / "skip").exists())
            self.assertTrue((shared / "venv.ready").is_file())

    def test_a_failed_sync_leaves_no_environment(self) -> None:
        result, shared, tmp = run("pull_request", FAKE_UV_FAIL="1")
        with tmp:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((shared / "venv").exists())
            self.assertFalse((shared / "venv.ready").exists())
            self.assertTrue((shared / "skip").is_file())

    def test_a_second_run_uses_the_kept_environment_and_compiles_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for _ in range(2):
                result, shared = run_in(root, "push")
                self.assertTrue((shared / "venv.ready").is_file(), result.stderr)
                self.assertTrue((shared / "venv" / "bin" / "python").is_file())
            self.assertIn("using the kept environment", result.stdout)
            self.assertEqual(len((root / "compiles.log").read_text().splitlines()), 1)

    def test_an_environment_of_another_lock_file_or_a_half_built_one_is_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run_in(root, "push")
            (kept,) = (root / "cache" / "run-venvs").iterdir()
            other = kept.with_name("0" * 16)
            (other / "lib").mkdir(parents=True)
            (kept / "compiled").unlink()
            (kept / "left-over").touch()
            result, shared = run_in(root, "push")
            self.assertTrue((shared / "venv.ready").is_file(), result.stderr)
            self.assertEqual([kept], list(kept.parent.iterdir()))
            self.assertFalse((kept / "left-over").exists())
            self.assertTrue((kept / "compiled").is_file())

    def test_an_environment_whose_compile_was_stopped_is_used_once_and_built_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            result, shared = run_in(root, "push", FAKE_COMPILE_EXIT="137")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((shared / "venv.ready").is_file())
            self.assertIn("did not finish", result.stderr)
            result, shared = run_in(root, "push")
            self.assertIn("no kept environment", result.stdout)

    def test_the_programs_of_the_old_folders_move_to_the_shared_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            programs = pathlib.Path(tmp) / "cache" / "jax"
            for stage, names in (("sim", ("a-cache", "a-atime", "b-cache")), ("sim-2", ("b-cache", "c-cache"))):
                (programs / stage / "compile-misses").mkdir(parents=True)
                (programs / stage / "compile-misses" / f"{stage}.json").write_text(stage)
                for name in names:
                    (programs / stage / name).write_text(name)
            os.utime(programs / "sim" / "a-cache", (1000, 1000))
            for _ in range(2):  # the second run finds nothing to move and keeps what is there
                run_in(pathlib.Path(tmp), "push")
                self.assertEqual([path.name for path in programs.iterdir()], ["shared"])
                shared = programs / "shared"
                self.assertEqual(
                    sorted(path.name for path in shared.iterdir()), ["a-cache", "b-cache", "c-cache", "compile-misses"]
                )
                self.assertEqual((shared / "a-cache").stat().st_mtime, 1000)
                self.assertEqual((shared / "compile-misses" / "sim-2.json").read_text(), "sim-2")

    def test_a_kept_environment_that_no_longer_syncs_is_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run_in(root, "push")
            # In a stage that uses the run's environment, the Makefile sets UV_NO_SYNC. The sync must still run.
            result, shared = run_in(root, "push", FAKE_UV_FAIL="1", UV_NO_SYNC="1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((shared / "venv.ready").exists())
            self.assertFalse((root / "cache" / "run-venvs").exists())


if __name__ == "__main__":
    unittest.main()
