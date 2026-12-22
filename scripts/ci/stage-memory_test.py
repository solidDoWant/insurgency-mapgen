#!/usr/bin/env python3
"""Tests scripts/ci/stage-memory.sh: it keeps the command's exit status and prints the cgroup peak."""

import os
import pathlib
import re
import subprocess
import tempfile
import threading
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "stage-memory.sh"
# Inherited from a push run, it would make these runs stamp the real cache volume.
os.environ.pop("CI_EVENT", None)


def run(cgroup: pathlib.Path, *command: str, poll: str = "2") -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "MEMORY_CGROUP_DIR": str(cgroup),
        "MEMORY_SAMPLE_AFTER": "0",
        "MEMORY_SAMPLE_EVERY": "0",
        "MEMORY_GATE_SETTLE": "0",
        "MEMORY_GATE_POLL": poll,
        "MEMORY_GATE_DIR": str(cgroup / "gate"),
        # A real stage's file, inherited from the CI pod, must never receive these runs' lines.
        "STAGE_TABLE_FILE": str(cgroup / "table.txt"),
    }
    return subprocess.run([str(SCRIPT), "unit", *command], env=env, capture_output=True, text=True)


class StageMemory(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cgroup = pathlib.Path(tmp.name)

    def test_prints_the_peak_in_mebibytes(self) -> None:
        (self.cgroup / "memory.peak").write_text(f"{3 * 1024 * 1024 * 1024 + 5}\n")
        result = run(self.cgroup, "true")
        self.assertEqual(result.returncode, 0)
        self.assertIn("::: peak memory of unit: 3072 MiB", result.stdout)

    def test_prints_cpu_seconds_used_by_the_command(self) -> None:
        (self.cgroup / "cpu.stat").write_text("usage_usec 5000000\n")
        script = f"echo 'usage_usec 12000000' > {self.cgroup}/cpu.stat"
        result = run(self.cgroup, "sh", "-c", script)
        self.assertIn("::: cpu of unit: 7 s of ", result.stdout)

    def test_prints_one_table_line_and_appends_it_to_the_table_file(self) -> None:
        (self.cgroup / "memory.peak").write_text(f"{2 * 1024 * 1024}\n")
        (self.cgroup / "cpu.stat").write_text("usage_usec 1000000\n")
        table = self.cgroup / "table.txt"
        result = run(self.cgroup, "true")
        # The wall and queued seconds depend on how busy the machine is, so any whole number passes.
        pattern = re.compile(r"^::: stage-table: unit wall \d+ s, cpu 0 s, peak 2 MiB, queued \d+ s$", re.MULTILINE)
        self.assertRegex(result.stdout, pattern)
        self.assertRegex(table.read_text(), pattern)
        self.assertEqual(len(table.read_text().splitlines()), 1)

    def test_prints_the_hit_rate_of_the_result_cache_when_the_command_wrote_one(self) -> None:
        result = run(self.cgroup, "sh", "-c", 'echo "3 of 9" >"$MAPGEN_RESULT_CACHE_FILE"')
        self.assertIn("::: result cache of unit: 3 of 9 test files skipped\n", result.stdout)
        self.assertNotIn("result cache", run(self.cgroup, "true").stdout)

    def test_table_line_counts_the_seconds_the_stage_queued_at_the_memory_gate(self) -> None:
        (self.cgroup / "memory.peak").write_text("1048576\n")
        gate = self.cgroup / "gate"
        gate.mkdir()
        other = gate / "run.other"
        other.write_text("999999\n")
        timer = threading.Timer(3.0, other.unlink)
        timer.start()
        self.addCleanup(timer.cancel)
        result = run(self.cgroup, "true", poll="1")
        match = re.search(r"stage-table: unit wall (\d+) s, .* queued (\d+) s", result.stdout)
        assert match is not None, result.stdout
        self.assertGreaterEqual(int(match.group(2)), 2)
        self.assertGreaterEqual(int(match.group(1)), int(match.group(2)))

    def test_a_run_never_writes_to_the_table_file_of_the_environment_it_started_in(self) -> None:
        real = self.cgroup / "real-stage.table"
        os.environ["STAGE_TABLE_FILE"] = str(real)
        self.addCleanup(os.environ.pop, "STAGE_TABLE_FILE")
        run(self.cgroup, "true")
        self.assertFalse(real.exists())

    def test_gives_the_command_a_thread_budget(self) -> None:
        result = run(self.cgroup, "sh", "-c", 'echo "$OMP_NUM_THREADS $OPENBLAS_NUM_THREADS $XLA_FLAGS"')
        self.assertIn("1 1 --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", result.stdout)

    def test_keeps_the_exit_status_of_the_command(self) -> None:
        (self.cgroup / "memory.peak").write_text("1048576\n")
        result = run(self.cgroup, "sh", "-c", "exit 7")
        self.assertEqual(result.returncode, 7)
        self.assertIn("1 MiB", result.stdout)

    def test_prints_nothing_when_the_peak_is_unreadable(self) -> None:
        result = run(self.cgroup, "echo", "hi")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "hi\n")

    def test_repeats_failing_test_ids_after_the_peak_line(self) -> None:
        (self.cgroup / "memory.peak").write_text("1048576\n")
        node = "tests/pkg/test_server.py::" + "test_" + "x" * 80
        script = f"echo '1 failed in 3s'; echo 'FAILED {node}' > \"$MAPGEN_FAILED_TESTS_FILE\"; exit 1"
        result = run(self.cgroup, "sh", "-c", script)
        self.assertEqual(result.returncode, 1)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[-1], f"FAILED {node}")
        self.assertIn("::: peak memory of unit: 1 MiB", lines[-2])
        self.assertGreaterEqual(len(lines[-1]), 90)

    def test_prints_test_and_file_times_when_the_hang_guard_stops_the_command(self) -> None:
        script = "printf '1.500 a.py::t1\\n2.000 a.py::t2\\n4.250 b.py::t3\\n' > \"$MAPGEN_TEST_TIMES_FILE\"; exit 124"
        result = run(self.cgroup, "sh", "-c", script)
        self.assertEqual(result.returncode, 124)
        lines = result.stdout.splitlines()
        self.assertIn("    4.25s b.py::t3", lines)
        self.assertIn("    3.50s a.py", lines)
        self.assertIn("    4.25s b.py", lines)

    def test_prints_no_times_when_the_command_fails_without_the_guard(self) -> None:
        script = "printf '1.500 a.py::t1\\n' > \"$MAPGEN_TEST_TIMES_FILE\"; exit 1"
        result = run(self.cgroup, "sh", "-c", script)
        self.assertNotIn("a.py", result.stdout)

    def test_prints_no_test_lines_when_the_command_passes(self) -> None:
        (self.cgroup / "memory.peak").write_text("1048576\n")
        script = "echo 'FAILED a.py::t' > \"$MAPGEN_FAILED_TESTS_FILE\""
        result = run(self.cgroup, "sh", "-c", script)
        self.assertEqual(result.stdout.splitlines()[-1], "::: peak memory of unit: 1 MiB")

    def test_samples_every_stage_container_and_keeps_the_highest_total(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docker = pathlib.Path(tmp) / "docker"
            docker.write_text("#!/bin/sh\necho 'stage-a 1.5GiB / 6GiB'\necho 'stage-b 512MiB / 6GiB'\n")
            docker.chmod(0o755)
            env = {
                **os.environ,
                "PATH": f"{tmp}:{os.environ['PATH']}",
                "MEMORY_CGROUP_DIR": str(self.cgroup),
                "MEMORY_SAMPLE_AFTER": "0",
                "MEMORY_SAMPLE_EVERY": "1",
                "MEMORY_GATE_SETTLE": "0",
                "MEMORY_GATE_DIR": str(self.cgroup / "gate"),
            }
            result = subprocess.run([str(SCRIPT), "sim", "sleep", "2"], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn(
            "::: memory during sim: total 2048 MiB (peak so far 2048 MiB): stage-a=1536 stage-b=512",
            result.stdout,
        )

    def _run_with_container(
        self, mib: int, budget: str, command: list[str], extra: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            docker = pathlib.Path(tmp) / "docker"
            docker.write_text(f"#!/bin/sh\necho 'stage-sim {mib}MiB / 12GiB'\n")
            docker.chmod(0o755)
            env = {
                **os.environ,
                "PATH": f"{tmp}:{os.environ['PATH']}",
                "MEMORY_CGROUP_DIR": str(self.cgroup),
                "MEMORY_SAMPLE_AFTER": "1",
                "MEMORY_SAMPLE_EVERY": "1",
                "MEMORY_GATE_SETTLE": "0",
                "MEMORY_GATE_DIR": str(self.cgroup / "gate"),
                "MEMORY_STAGE_BUDGET_MIB": budget,
                **(extra or {}),
            }
            return subprocess.run([str(SCRIPT), "sim", *command], env=env, capture_output=True, text=True)

    def test_a_push_run_stamps_the_end_of_a_stage_on_the_cache_volume(self) -> None:
        def stamped(event: str, label: str, command: str) -> list[str]:
            with tempfile.TemporaryDirectory() as tmp:
                uv = pathlib.Path(tmp) / "uv"
                uv.write_text(f"#!/bin/sh\necho {tmp}/cache\n")
                uv.chmod(0o755)
                env = {
                    **os.environ,
                    "PATH": f"{tmp}:{os.environ['PATH']}",
                    "MEMORY_CGROUP_DIR": str(self.cgroup),
                    "MEMORY_SAMPLE_EVERY": "0",
                    "MEMORY_GATE_SETTLE": "0",
                    "MEMORY_GATE_DIR": str(self.cgroup / "gate"),
                    "STAGE_TABLE_FILE": str(self.cgroup / "table.txt"),
                    "CI_EVENT": event,
                }
                result = subprocess.run([str(SCRIPT), label, command], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0 if command == "true" else 1)
                return sorted(p.name for p in (pathlib.Path(tmp) / "cache").glob("sim-refill/*"))

        self.assertEqual(stamped("push", "sim-3", "true"), ["any", "sim-3"])
        self.assertEqual(stamped("push", "sim-3", "false"), ["any", "sim-3"])
        self.assertEqual(stamped("push", "unit", "true"), ["any"])
        self.assertEqual(stamped("pull_request", "sim-3", "true"), [])

    def test_a_stage_over_its_memory_budget_fails_and_names_the_running_test(self) -> None:
        command = ["sh", "-c", 'echo "tests/sim/test_x.py::test_big" > "$MAPGEN_CURRENT_TEST_FILE"; sleep 3']
        result = self._run_with_container(3073, "3072", command)
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "over its memory budget of 3072 MiB: 3073 MiB while running tests/sim/test_x.py::test_big", result.stdout
        )

    def test_a_pull_request_stage_over_its_memory_budget_still_fails_and_names_the_running_test(self) -> None:
        command = ["sh", "-c", 'echo "tests/sim/test_x.py::test_big" > "$MAPGEN_CURRENT_TEST_FILE"; sleep 3']
        extra = {"MEMORY_GATE_PLAN": "pull-request", "MEMORY_POD_LIMIT_MIB": "4096", "MEMORY_GATE_FIRST": "unit"}
        result = self._run_with_container(3585, "3584", command, extra)
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "over its memory budget of 3584 MiB: 3585 MiB while running tests/sim/test_x.py::test_big", result.stdout
        )

    def test_a_stage_at_exactly_its_memory_budget_passes(self) -> None:
        result = self._run_with_container(3072, "3072", ["sleep", "2"])
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("memory budget", result.stdout)


if __name__ == "__main__":
    unittest.main()
