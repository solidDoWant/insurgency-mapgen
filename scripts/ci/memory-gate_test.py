#!/usr/bin/env python3
"""Tests scripts/ci/memory-gate.sh: stages whose peaks do not fit the budget run one after another."""

import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

# Run as a script (the Makefile does), sys.path starts at scripts/ci, so the repository root is added for `tests`.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tests import compile_budget  # noqa: E402

SCRIPT = pathlib.Path(__file__).resolve().parent / "memory-gate.sh"

# Each fake stage logs its start and end with a timestamp-free counter, so the order is exact.
BODY = (
    'echo "start $0" >>"$LOG"; while [ -n "${HOLD:-}" ] && [ "$0" = hold ] && [ ! -e "$HOLD" ]; do sleep 0.05; done; '
    'sleep "${NAP:-1}"; echo "end $0" >>"$LOG"'
)


def descendants(pid: int) -> list[int]:
    """The processes below `pid` (children, their children, ...), read from /proc."""
    parents: dict[int, list[int]] = {}
    for stat in pathlib.Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        parents.setdefault(int(fields[1]), []).append(int(stat.parent.name))
    found, todo = [], [pid]
    while todo:
        for child in parents.get(todo.pop(), []):
            found.append(child)
            todo.append(child)
    return found


def alive(pid: int) -> bool:
    """True while `pid` runs (a zombie, ended but not yet reaped, counts as ended)."""
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def stop(process: subprocess.Popen[str]) -> None:
    """Kill a gate and every process below it (its heartbeat and its command), then reap it. A test that
    fails or times out would otherwise leave them running, holding the output of the stage that runs the tests."""
    running = [process.pid, *descendants(process.pid)] if process.poll() is None else []
    for pid in running:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.communicate(timeout=30)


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
        process = subprocess.Popen(
            [str(SCRIPT), label, "sh", "-c", BODY, label], env=env, stderr=subprocess.PIPE, text=True
        )
        self.addCleanup(stop, process)
        return process

    def without_hold(self) -> list[str]:
        return [e for e in self.events() if not e.endswith(" hold")]

    def events(self) -> list[str]:
        return self.log.read_text().split("\n")[:-1]

    def launch_waiting_together(self, stages: list[tuple[str, int, int]]) -> list[subprocess.Popen[str]]:
        """Start `(label, MiB, seconds)` stages so all of them are waiting at the same moment, whatever the
        speed of the machine: a `hold` stage takes the whole budget until every other stage has registered."""
        release = self.dir / "release"
        os.environ["HOLD"] = str(release)
        try:
            hold = self.launch("hold", 800, settle="0")
            deadline = time.monotonic() + 30
            while not (self.dir / "gate" / "run.hold").exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            launched = [self.launch(label, mib, settle="0", seconds=secs) for label, mib, secs in stages]
            while time.monotonic() < deadline:
                if all((self.dir / "gate" / f"wait.{label}").exists() for label, _, _ in stages):
                    break
                time.sleep(0.05)
        finally:
            del os.environ["HOLD"]
        release.touch()
        hold.communicate(timeout=60)
        return launched

    def test_stages_over_the_budget_run_in_sequence_biggest_first(self) -> None:
        # Budget is 800 MiB: 500 and 400 together do not fit.
        small, big = self.launch_waiting_together([("small", 400, 100), ("big", 500, 100)])
        for p in (small, big):
            p.communicate(timeout=60)
        self.assertEqual(self.without_hold(), ["start big", "end big", "start small", "end small"])

    def test_the_stage_with_more_memory_times_seconds_goes_first_even_when_smaller(self) -> None:
        # Budget is 800 MiB: 500 and 400 together do not fit; 400 MiB for 900 s outweighs 500 MiB for 100 s.
        big, long = self.launch_waiting_together([("big", 500, 100), ("long", 400, 900)])
        for p in (big, long):
            p.communicate(timeout=60)
        self.assertEqual(self.without_hold(), ["start long", "end long", "start big", "end big"])

    def test_unit_goes_before_a_longer_and_bigger_waiting_stage(self) -> None:
        # Budget is 800 MiB: unit (300) and long (600) do not fit together; long runs longer but unit goes first.
        long, unit = self.launch_waiting_together([("long", 600, 900), ("unit", 300, 10)])
        for p in (long, unit):
            p.communicate(timeout=60)
        self.assertEqual(self.without_hold(), ["start unit", "end unit", "start long", "end long"])

    def test_unit_goes_before_a_bigger_waiting_stage(self) -> None:
        # Budget is 800 MiB: unit (300) and big (600) do not fit together; big is bigger but unit goes first.
        big, unit = self.launch_waiting_together([("big", 600, 100), ("unit", 300, 100)])
        for p in (big, unit):
            p.communicate(timeout=60)
        self.assertEqual(self.without_hold(), ["start unit", "end unit", "start big", "end big"])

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

    def wait_registered(self, process: subprocess.Popen[str], label: str) -> None:
        registered = self.dir / "gate" / f"run.{label}"
        deadline = time.monotonic() + 30
        while not registered.exists():
            self.assertIsNone(process.poll())
            self.assertLess(time.monotonic(), deadline, f"{label} never registered")
            time.sleep(0.05)

    def test_a_killed_gate_leaves_no_heartbeat(self) -> None:
        # A hang guard's KILL skips the gate's EXIT trap; the heartbeat must still end on its own.
        os.environ["NAP"] = "60"
        try:
            gate = self.launch("killed", 100, settle="0")
        finally:
            del os.environ["NAP"]
        self.wait_registered(gate, "killed")
        # The run file is written just before the heartbeat subshell starts, so wait for the subshell.
        deadline = time.monotonic() + 30
        while True:
            heartbeat = [
                pid
                for pid in descendants(gate.pid)
                if alive(pid)
                and pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
                == pathlib.Path(f"/proc/{gate.pid}/cmdline").read_bytes()
            ]
            if heartbeat or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        self.assertEqual(len(heartbeat), 1, "the gate has one heartbeat subshell")
        # The gate and its command are killed, as a hang guard kills them; the heartbeat has to notice.
        spared = {heartbeat[0], *descendants(heartbeat[0])}
        for pid in [gate.pid, *descendants(gate.pid)]:
            if pid not in spared:
                os.kill(pid, signal.SIGKILL)
        gate.wait(timeout=30)
        deadline = time.monotonic() + 15
        try:
            while alive(heartbeat[0]):
                self.assertLess(time.monotonic(), deadline, "the heartbeat outlived its killed gate")
                time.sleep(0.1)
        finally:
            for pid in [heartbeat[0], *descendants(heartbeat[0])]:
                if alive(pid):
                    os.kill(pid, signal.SIGKILL)

    def test_the_gate_output_ends_when_its_command_ends(self) -> None:
        # Nothing the gate leaves behind may hold its output open: a caller reading it to the end would wait.
        os.environ["NAP"] = "0"
        try:
            start = time.monotonic()
            gate = self.launch("quick", 100, settle="0")
        finally:
            del os.environ["NAP"]
        gate.communicate(timeout=60)
        # The heartbeat sleeps 5 s at a time; its sleep used to hold the output that long.
        self.assertLess(time.monotonic() - start, 4.5)

    def test_a_waiting_gate_stops_waiting_when_its_directory_goes(self) -> None:
        gate_dir = self.dir / "gate"
        gate_dir.mkdir()
        (gate_dir / "run.big").write_text("700\n")
        waiting = self.launch("waiting", 400, settle="0")
        # The gate touches its wait file after every look at the running stages that does not admit it, so a newer
        # time than the first one means it has looked, is waiting, and holds no lock.
        deadline = time.monotonic() + 30
        wait_file = gate_dir / "wait.waiting"
        while not wait_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        first = wait_file.stat().st_mtime_ns
        while wait_file.exists() and wait_file.stat().st_mtime_ns == first and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertIsNone(waiting.poll())
        shutil.rmtree(gate_dir)
        _, err = waiting.communicate(timeout=30)
        self.assertIn("::: memory gate: waiting starts ungated", err)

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

    def test_a_pull_request_plans_lint_and_docs_though_docs_has_no_master_plan(self) -> None:
        self.assertIn("expected 1024 MiB", self.plan_of("lint", "pull-request"))
        self.assertIn("expected 384 MiB", self.plan_of("docs", "pull-request"))

    def test_a_nowait_stage_starts_beside_a_full_pod_and_counts_against_the_budget(self) -> None:
        # Budget 800: "unit" (700) runs; "lint" (500) starts at once beside it with MEMORY_GATE_NOWAIT, and
        # "small" (200), which fits beside unit alone, waits until lint ends.
        os.environ["NAP"] = "3"
        try:
            unit = self.launch("unit", 700, settle="0")
            self.wait_registered(unit, "unit")
            os.environ["MEMORY_GATE_NOWAIT"] = "1"
            os.environ["NAP"] = "2"
            try:
                lint = self.launch("lint", 500, settle="5")
            finally:
                del os.environ["MEMORY_GATE_NOWAIT"]
            self.wait_registered(lint, "lint")
            os.environ["NAP"] = "0"
            small = self.launch("small", 100, settle="0")
        finally:
            del os.environ["NAP"]
        for p in (unit, lint, small):
            p.communicate(timeout=60)
        events = self.events()
        self.assertLess(events.index("start lint"), events.index("end unit"))
        self.assertLess(events.index("end lint"), events.index("start small"))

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
        stages.update({f"sim-{n}": f"SIM_{n}_TESTS" for n in range(2, sim_groups.GROUPS + 1)})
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


class ColdPlan(unittest.TestCase):
    """`sim` stages on a cold JAX compile cache: at most MEMORY_GATE_COLD_MAX of them run at once."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.log = self.dir / "log"
        # A repository with two commits; the second changes the simulator.
        self.repo = self.dir / "repo"
        (self.repo / "src/mapgen/sim").mkdir(parents=True)
        (self.repo / "docs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git[:3], "init", "-q"], check=True)
        (self.repo / "src/mapgen/sim/core.py").write_text("a = 1\n")
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "one"], check=True)
        self.before_sim_change = self.head()
        (self.repo / "src/mapgen/sim/core.py").write_text("a = 2\n")
        subprocess.run([*git, "commit", "-qam", "two"], check=True)
        (self.repo / "docs/page.md").write_text("words\n")
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "three"], check=True)
        self.before_docs_change = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD~1"], capture_output=True, text=True, check=True
        ).stdout.strip()

    def head(self) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()

    def launch(
        self,
        label: str,
        saved: str | None,
        command: list[str] | None = None,
        nap: str = "1",
        expected: int = 100,
        stats: tuple[int, int] | None = None,
    ) -> subprocess.Popen[str]:
        """A stage of `expected` MiB (the budget is 800 MiB) whose JAX cache saved commit `saved` (None: no commit)."""
        cache = self.dir / f"jax-{label}"
        (cache / "compile-misses").mkdir(parents=True, exist_ok=True)
        if saved is not None:
            (cache / "compile-misses" / f"{label}.commit").write_text(saved + "\n")
        if stats is not None:
            # The writer the test run uses, so the gate's parsing is checked against the real format.
            compile_budget.save_stats(cache / "compile-misses" / f"{label}.stats.json", stats[0], stats[1])
        env = {
            **os.environ,
            "MEMORY_GATE_DIR": str(self.dir / "gate"),
            "MEMORY_EXPECTED_MIB": str(expected),
            "MEMORY_EXPECTED_SECONDS": "100",
            "MEMORY_POD_LIMIT_MIB": "1000",
            "MEMORY_CGROUP_DIR": str(self.dir),
            "MEMORY_GATE_SETTLE": "1",
            "MEMORY_GATE_POLL": "0.2",
            "MEMORY_GATE_COLD_MAX": "2",
            "JAX_COMPILATION_CACHE_DIR": str(cache),
            "LOG": str(self.log),
            "NAP": nap,
        }
        process = subprocess.Popen(
            [str(SCRIPT), label, *(command or ["sh", "-c", BODY, label])],
            env=env,
            cwd=self.repo,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(lambda: process.poll() is None and process.kill())
        return process

    def most_at_once(self) -> int:
        running, most = 0, 0
        for event in self.log.read_text().split("\n")[:-1]:
            running += 1 if event.startswith("start") else -1
            most = max(most, running)
        return most

    def run_all(self, processes: list[subprocess.Popen[str]]) -> list[str]:
        return [p.communicate(timeout=60)[1] for p in processes]

    def test_at_most_two_cold_sim_stages_run_at_once(self) -> None:
        # The three fit the memory budget together; with no commit saved in their caches they are cold.
        errs = self.run_all([self.launch(label, None) for label in ("sim", "sim-2", "sim-3")])
        self.assertEqual(self.most_at_once(), 2)
        self.assertTrue(any("no commit saved in its compile cache" in e for e in errs), errs)

    def test_warm_sim_stages_run_together(self) -> None:
        head = self.head()
        errs = self.run_all([self.launch(label, head) for label in ("sim", "sim-2", "sim-3")])
        self.assertEqual(self.most_at_once(), 3)
        self.assertFalse(any("cold JAX cache" in e for e in errs), errs)

    def test_a_simulator_change_with_no_saved_counts_makes_the_cache_cold(self) -> None:
        errs = self.run_all([self.launch(label, self.before_sim_change) for label in ("sim", "sim-2", "sim-3")])
        self.assertEqual(self.most_at_once(), 2)
        self.assertIn("no cache counts are saved", errs[0])

    def test_a_simulator_change_after_a_mostly_warm_run_keeps_the_cache_warm(self) -> None:
        # 25 of 100 programs missed is the limit: not over it.
        errs = self.run_all(
            [self.launch(label, self.before_sim_change, stats=(75, 25)) for label in ("sim", "sim-2", "sim-3")]
        )
        self.assertEqual(self.most_at_once(), 3)
        self.assertFalse(any("cold JAX cache" in e for e in errs), errs)

    def test_a_simulator_change_after_a_run_that_missed_most_programs_makes_the_cache_cold(self) -> None:
        # 26 of 100 is one over the limit.
        errs = self.run_all(
            [self.launch(label, self.before_sim_change, stats=(74, 26)) for label in ("sim", "sim-2", "sim-3")]
        )
        self.assertEqual(self.most_at_once(), 2)
        self.assertIn("its last run missed 26 of 100 programs", errs[0])

    def test_a_lock_file_change_makes_the_cache_cold_whatever_the_last_run_did(self) -> None:
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        before = self.head()
        (self.repo / "uv.lock").write_text("jax 2\n")
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "lock"], check=True)
        errs = self.run_all([self.launch(label, before, stats=(100, 0)) for label in ("sim", "sim-2", "sim-3")])
        self.assertEqual(self.most_at_once(), 2)
        self.assertIn("uv.lock changed since its cache's commit", errs[0])

    def test_a_change_outside_the_simulator_keeps_the_cache_warm(self) -> None:
        self.run_all([self.launch(label, self.before_docs_change) for label in ("sim", "sim-2", "sim-3")])
        self.assertEqual(self.most_at_once(), 3)

    def test_other_stages_are_never_cold(self) -> None:
        self.run_all([self.launch(label, None) for label in ("unit", "solve", "perf")])
        self.assertEqual(self.most_at_once(), 3)

    def test_a_cold_stage_held_by_the_limit_does_not_hold_back_another_stage(self) -> None:
        # sim and sim-2 run cold; sim-3 (cold, bigger, so it would go first) waits for the limit; unit fits
        # the memory left and starts before the cold stages end.
        first = [self.launch("sim", None, nap="3"), self.launch("sim-2", None, nap="3")]
        deadline = time.monotonic() + 30
        while len(list((self.dir / "gate").glob("run.*"))) < 2:
            self.assertLess(time.monotonic(), deadline, "the cold stages never started")
            time.sleep(0.05)
        later = [self.launch("sim-3", None, nap="1", expected=300), self.launch("unit", self.head(), nap="1")]
        self.run_all(first + later)
        events = self.log.read_text().split("\n")[:-1]
        self.assertLess(events.index("start unit"), events.index("end sim"))
        self.assertGreater(events.index("start sim-3"), min(events.index("end sim"), events.index("end sim-2")))

    def test_the_hang_guard_does_not_run_while_a_stage_waits(self) -> None:
        # The guard is inside the gate's command (as in ci.yaml), so the 2 s guard of the waiting stage only
        # starts once it is admitted, though it waits about 3 s for the cold limit.
        guarded = ["timeout", "-s", "INT", "-k", "10", "2", "sh", "-c", BODY, "sim-3"]
        running = [self.launch("sim", None, nap="4"), self.launch("sim-2", None, nap="4")]
        waiting = self.launch("sim-3", None, command=guarded, nap="1")
        self.run_all(running)
        _, err = waiting.communicate(timeout=60)
        self.assertEqual(waiting.returncode, 0, err)
        waited = re.search(r"memory plan of sim-3: .*waited (\d+) s", err)
        assert waited, err
        # It waited longer than its own guard, and its guard did not stop it.
        self.assertGreaterEqual(int(waited.group(1)), 2, err)


if __name__ == "__main__":
    unittest.main()
