#!/usr/bin/env python3
"""Tests scripts/ci/memory-gate.sh: stages whose peaks do not fit the budget run one after another."""

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "memory-gate.sh"

# Each fake stage logs its start and end with a timestamp-free counter, so the order is exact.
BODY = 'echo "start $0" >>"$LOG"; sleep "${NAP:-1}"; echo "end $0" >>"$LOG"'


class MemoryGate(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.log = self.dir / "log"

    def launch(
        self, label: str, expected: int, limit: int = 1000, settle: str = "1", seconds: int = 100
    ) -> subprocess.Popen[str]:
        env = {
            **os.environ,
            "MEMORY_GATE_DIR": str(self.dir / "gate"),
            "MEMORY_EXPECTED_MIB": str(expected),
            "MEMORY_EXPECTED_SECONDS": str(seconds),
            "MEMORY_POD_LIMIT_MIB": str(limit),
            "MEMORY_CGROUP_DIR": str(self.dir),
            "MEMORY_GATE_SETTLE": settle,
            "MEMORY_GATE_POLL": "0.2",
            "MEMORY_GATE_FIRST": "unit",
            "LOG": str(self.log),
        }
        return subprocess.Popen(
            [str(SCRIPT), label, "sh", "-c", BODY, label], env=env, stderr=subprocess.PIPE, text=True
        )

    def events(self) -> list[str]:
        return self.log.read_text().split("\n")[:-1]

    def test_stages_over_the_budget_run_in_sequence_biggest_first(self) -> None:
        # Budget is 800 MiB: 500 and 400 together do not fit.
        small = self.launch("small", 400)
        big = self.launch("big", 500)
        for p in (small, big):
            p.communicate(timeout=60)
        self.assertEqual(self.events(), ["start big", "end big", "start small", "end small"])

    def test_the_stage_with_more_memory_times_seconds_goes_first_even_when_smaller(self) -> None:
        # Budget is 800 MiB: 500 and 400 together do not fit; 400 MiB for 900 s outweighs 500 MiB for 100 s.
        # A long settle keeps the order independent of how fast each gate process starts on a loaded node.
        big = self.launch("big", 500, seconds=100, settle="4")
        long = self.launch("long", 400, seconds=900, settle="4")
        for p in (big, long):
            p.communicate(timeout=60)
        self.assertEqual(self.events(), ["start long", "end long", "start big", "end big"])

    def test_unit_goes_before_a_longer_and_bigger_waiting_stage(self) -> None:
        # Budget is 800 MiB: unit (300) and long (600) do not fit together; long runs longer but unit goes first.
        # A long settle gives the second gate process time to register on a loaded node, so the order
        # does not depend on how fast each process starts.
        long = self.launch("long", 600, seconds=900, settle="6")
        unit = self.launch("unit", 300, seconds=10, settle="6")
        for p in (long, unit):
            p.communicate(timeout=60)
        self.assertEqual(self.events(), ["start unit", "end unit", "start long", "end long"])

    def test_unit_goes_before_a_bigger_waiting_stage(self) -> None:
        # Budget is 800 MiB: unit (300) and big (600) do not fit together; big is bigger but unit goes first.
        big = self.launch("big", 600)
        unit = self.launch("unit", 300)
        for p in (big, unit):
            p.communicate(timeout=60)
        self.assertEqual(self.events(), ["start unit", "end unit", "start big", "end big"])

    def test_stages_that_fit_together_run_together(self) -> None:
        a = self.launch("a", 300)
        b = self.launch("b", 400)
        for p in (a, b):
            p.communicate(timeout=60)
        self.assertEqual(sorted(self.events()[:2]), ["start a", "start b"])

    def test_a_small_stage_starts_beside_a_running_one_while_a_bigger_stage_waits(self) -> None:
        # Budget 800: "running" (500) runs, "big" (400) does not fit beside it, "small" (200) does.
        os.environ["NAP"] = "4"
        running = self.launch("running", 500, settle="0")
        big = self.launch("big", 400, settle="1")
        small = self.launch("small", 200, settle="1")
        del os.environ["NAP"]
        for p in (running, big, small):
            p.communicate(timeout=60)
        events = self.events()
        self.assertLess(events.index("start small"), events.index("end running"))
        self.assertLess(events.index("end running"), events.index("start big"))

    def test_a_waiting_stage_logs_why_it_waits(self) -> None:
        # The running stage must be registered, and still running, when the big one first looks.
        os.environ["NAP"] = "4"
        running = self.launch("running", 500, settle="0")
        del os.environ["NAP"]
        registered = self.dir / "gate" / "run.running"
        deadline = time.monotonic() + 30
        while not registered.exists():
            self.assertIsNone(running.poll())
            self.assertLess(time.monotonic(), deadline, "the running stage never registered")
            time.sleep(0.05)
        env_log = {"MEMORY_GATE_LOG_EVERY": "0"}
        os.environ.update(env_log)
        try:
            big = self.launch("big", 400, settle="1")
        finally:
            del os.environ["MEMORY_GATE_LOG_EVERY"]
        _, err = big.communicate(timeout=60)
        running.communicate(timeout=60)
        self.assertIn("::: memory gate: big waits", err)
        self.assertIn("running=500", err)

    def test_a_stage_file_that_vanishes_while_listed_does_not_hide_the_running_stages(self) -> None:
        # A stage that ends between the listing and the age check removes its file. A fake `stat` fails for
        # that file, as the real one does once it is gone; the running stage listed after it still counts.
        gate = self.dir / "gate"
        gate.mkdir()
        (gate / "run.aaa").write_text("100\n")
        (gate / "run.zzz").write_text("600\n")
        fake = self.dir / "bin"
        fake.mkdir()
        real_stat = subprocess.run(["sh", "-c", "command -v stat"], capture_output=True, text=True).stdout.strip()
        (fake / "stat").write_text(f'#!/bin/sh\ncase "$*" in *run.aaa*) exit 1 ;; esac\nexec {real_stat} "$@"\n')
        (fake / "stat").chmod(0o755)
        os.environ["PATH"] = f"{fake}{os.pathsep}{os.environ['PATH']}"
        try:
            new = self.launch("new", 400, settle="0")
        finally:
            os.environ["PATH"] = os.environ["PATH"].split(os.pathsep, 1)[1]
        # Budget is 800 MiB: 400 does not fit beside the 600 MiB stage, so the new stage waits.
        with self.assertRaises(subprocess.TimeoutExpired):
            new.wait(timeout=3)
        self.assertFalse(self.log.exists())
        (gate / "run.zzz").unlink()
        new.communicate(timeout=60)
        self.assertEqual(self.events(), ["start new", "end new"])

    def test_keeps_the_exit_status_of_the_command(self) -> None:
        env = {
            **os.environ,
            "MEMORY_GATE_DIR": str(self.dir / "gate"),
            "MEMORY_EXPECTED_MIB": "10",
            "MEMORY_GATE_SETTLE": "0",
        }
        result = subprocess.run([str(SCRIPT), "x", "sh", "-c", "exit 5"], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 5)

    def test_prints_the_plan(self) -> None:
        p = self.launch("only", 100, settle="0")
        _, out = p.communicate(timeout=60)
        self.assertIn("::: memory plan of only: expected 100 MiB, budget 800 MiB", out)

    def test_a_stage_without_an_expected_peak_is_not_gated(self) -> None:
        env = {**os.environ, "MEMORY_GATE_DIR": str(self.dir / "gate")}
        result = subprocess.run([str(SCRIPT), "chart", "echo", "hi"], env=env, capture_output=True, text=True)
        self.assertEqual(result.stdout, "hi\n")

    def plan_of(self, label: str, plan: str) -> str:
        env = {
            **os.environ,
            "MEMORY_GATE_DIR": str(self.dir / "gate"),
            "MEMORY_GATE_SETTLE": "0",
            "MEMORY_POD_LIMIT_MIB": "4096",
            "MEMORY_CGROUP_DIR": str(self.dir),
        }
        env.pop("MEMORY_EXPECTED_MIB", None)
        if plan:
            env["MEMORY_GATE_PLAN"] = plan
        result = subprocess.run([str(SCRIPT), label, "true"], env=env, capture_output=True, text=True)
        return result.stderr

    def test_a_pull_request_plans_a_measured_stage_at_its_pull_request_peak(self) -> None:
        self.assertIn("expected 3161 MiB", self.plan_of("sim-9", "pull-request"))

    def test_a_pull_request_keeps_the_master_plan_of_a_stage_without_a_measured_peak(self) -> None:
        self.assertIn("expected 576 MiB", self.plan_of("solve", "pull-request"))

    def test_a_pull_request_plans_unit_below_its_master_plan(self) -> None:
        self.assertIn("expected 2706 MiB", self.plan_of("unit", "pull-request"))
        self.assertIn("expected 2496 MiB", self.plan_of("unit", ""))

    def test_a_pull_request_plans_sim_2_and_sim_3_at_their_pull_request_peaks(self) -> None:
        self.assertIn("expected 3161 MiB", self.plan_of("sim-2", "pull-request"))
        self.assertIn("expected 3161 MiB", self.plan_of("sim-3", "pull-request"))

    def test_a_pull_request_stage_with_a_master_plan_fits_the_pull_request_budget(self) -> None:
        # 80% of the 4096 MiB pull request pod: a plan above it waits until the pod is empty.
        for label in ("sim-2", "sim-3"):
            plan = self.plan_of(label, "pull-request")
            mib = int(plan.split("expected ")[1].split(" MiB")[0])
            self.assertLessEqual(mib, 3276, plan)

    def test_a_pull_request_plans_sim_slow_3_at_its_pull_request_peak(self) -> None:
        self.assertIn("expected 2382 MiB", self.plan_of("sim-slow-3", "pull-request"))

    def test_master_keeps_its_plan(self) -> None:
        self.assertIn("expected 2816 MiB", self.plan_of("sim-9", ""))
        self.assertIn("expected 3968 MiB", self.plan_of("sim-4", ""))

    def test_a_push_run_plans_lint_and_perf(self) -> None:
        self.assertIn("expected 1152 MiB", self.plan_of("lint", ""))
        self.assertIn("expected 1664 MiB", self.plan_of("perf", ""))

    def test_the_default_budget_is_80_percent_of_the_8_gib_push_pod(self) -> None:
        env = {**os.environ, "MEMORY_GATE_DIR": str(self.dir / "gate"), "MEMORY_GATE_SETTLE": "0"}
        for name in ("MEMORY_POD_LIMIT_MIB", "MEMORY_EXPECTED_MIB", "MEMORY_GATE_PLAN", "MEMORY_CGROUP_DIR"):
            env.pop(name, None)
        env["MEMORY_CGROUP_DIR"] = str(self.dir)
        result = subprocess.run([str(SCRIPT), "lint", "true"], env=env, capture_output=True, text=True)
        self.assertIn("budget 6553 MiB", result.stderr)

    def test_a_stage_plans_no_less_than_half_the_recorded_times_of_its_files(self) -> None:
        root = SCRIPT.parents[2]
        sys.path.insert(0, str(SCRIPT.parents[2] / "tests" / "ci"))
        import sim_groups

        recorded = json.loads((root / "tests/ci/file_seconds.json").read_text())
        makefile = (root / "Makefile").read_text()
        stages = {"sim-slow": "SIM_SLOW_1_TESTS", "sim-slow-2": "SIM_SLOW_2_TESTS", "sim-slow-3": "SIM_SLOW_3_TESTS"}
        stages.update({f"sim-{n}": f"SIM_{n}_TESTS" for n in range(2, 12)})
        stages["sim-pipeline"] = "SIM_PIPELINE_TESTS"
        checked = 0
        for label, var in stages.items():
            files = re.findall(rf"^{var} \+= (\S+\.py)$", makefile, re.M)
            if not files and (m := re.fullmatch(r"SIM_(\d+)_TESTS", var)):
                files = sim_groups.group(int(m.group(1)), root)
            if not files:
                continue
            checked += 1
            total = sum(recorded.get(f, 0) for f in files)
            plan = self.plan_of(label, "")
            planned = int(plan.split("planned run ")[1].split(" s")[0])
            self.assertGreaterEqual(planned * 2, total, f"{label} plans {planned} s, its files recorded {total} s")
        self.assertGreater(checked, 8)


if __name__ == "__main__":
    unittest.main()
