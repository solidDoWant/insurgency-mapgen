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

from tests.ci import sim_groups  # noqa: E402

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


def state(pid: int) -> tuple[str, int]:
    """The state letter of a process in /proc and its parent; ("Z", 0) when it is gone."""
    try:
        letter, parent = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[:2]
    except OSError:
        return "Z", 0
    return letter, int(parent)


def alive(pid: int) -> bool:
    """True while `pid` runs (a zombie, ended but not yet reaped, counts as ended)."""
    return state(pid)[0] != "Z"


def kill_tree(pid: int, spare: int = 0) -> None:
    """Kill a process and every process below it, but not `spare` and what is below that.

    Each process is stopped before its children are listed. Otherwise one that starts a child between the listing
    and the kill leaves that child running, and the child holds the output of the gate.
    """
    found: list[int] = []
    todo = [pid]
    while todo:
        for new in todo:
            try:
                os.kill(new, signal.SIGSTOP)
            except ProcessLookupError:
                continue
            found.append(new)
            deadline = time.monotonic() + 30
            while state(new)[0] not in "TZ" and time.monotonic() < deadline:
                time.sleep(0.001)
        spared = {spare, *descendants(spare)} if spare else set()
        todo = [p for p in descendants(pid) if p not in spared and p not in found and alive(p)]
    for one in found:
        try:
            os.kill(one, signal.SIGKILL)
        except ProcessLookupError:
            pass


def stop(process: subprocess.Popen[str]) -> None:
    """Kill a gate and every process below it (its heartbeat and its command), then reap it. A test that
    fails or times out would otherwise leave them running, holding the output of the stage that runs the tests."""
    if process.poll() is None:
        kill_tree(process.pid)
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
        # A stage that ends between the listing and the age check removes its file. A fake `stat` removes that file
        # before the real one looks at the listed files; the running stage listed after it still counts.
        gate = self.dir / "gate"
        gate.mkdir()
        (gate / "run.aaa").write_text("100\n")
        (gate / "run.zzz").write_text("600\n")
        fake = self.dir / "bin"
        fake.mkdir()
        real_stat = subprocess.run(["sh", "-c", "command -v stat"], capture_output=True, text=True).stdout.strip()
        (fake / "stat").write_text(
            f'#!/bin/sh\ncase "$*" in *run.aaa*) rm -f "{gate}/run.aaa" ;; esac\nexec {real_stat} "$@"\n'
        )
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
        # The heartbeat subshell starts before the command, so it is there once the command has logged its start. From
        # then on it is the gate's only child with the gate's own command line (a child it starts has that too, until it
        # runs its program).
        deadline = time.monotonic() + 30
        while not self.log.exists() or "start killed" not in self.log.read_text():
            self.assertLess(time.monotonic(), deadline, "the command never started")
            time.sleep(0.01)
        heartbeat = [
            pid
            for pid in descendants(gate.pid)
            if state(pid)[1] == gate.pid
            and alive(pid)
            and pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
            == pathlib.Path(f"/proc/{gate.pid}/cmdline").read_bytes()
        ]
        self.assertEqual(len(heartbeat), 1, "the gate has one heartbeat subshell")
        # The gate and its command are killed, as a hang guard kills them; the heartbeat has to notice.
        kill_tree(gate.pid, spare=heartbeat[0])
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
        self.assertIn("expected 384 MiB", self.plan_of("solve", "pull-request"))

    def test_a_pull_request_plans_unit_at_its_own_peak(self) -> None:
        self.assertIn("expected 1088 MiB", self.plan_of("unit", "pull-request"))
        self.assertIn("expected 1152 MiB", self.plan_of("unit", ""))

    def test_sim_unit_shards_plan_2688_mib_so_at_most_two_overlap_in_6144_mib_budget(self) -> None:
        for suffix in "abcdefgh":
            label = f"sim-unit-{suffix}"
            self.assertIn("expected 2688 MiB", self.plan_of(label, "pull-request"))
            self.assertIn("expected 2688 MiB", self.plan_of(label, ""))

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
        # Rows that `make refresh-stage-tables` never rewrites; each differs from its pull request plan.
        self.assertIn("expected 3584 MiB", self.plan_of("sim-slow", ""))
        self.assertIn("expected 2944 MiB", self.plan_of("sim-slow-2", ""))

    def test_a_pull_request_plans_lint_and_docs_though_docs_has_no_master_plan(self) -> None:
        self.assertIn("expected 832 MiB", self.plan_of("lint", "pull-request"))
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

    def part(self, *stages: str) -> None:
        (self.dir / "part-stages").write_text("".join(f"{s}\n" for s in stages))
        os.environ["CI_SHARED_DIR"] = str(self.dir)
        self.addCleanup(os.environ.pop, "CI_SHARED_DIR", None)

    def test_a_daily_stage_starts_after_the_waiting_quick_ones_in_the_order_of_the_part(self) -> None:
        self.part("late", "later")
        together = [("later", 600, 900), ("quick", 600, 1), ("late", 600, 100)]
        for p in self.launch_waiting_together(together):
            p.communicate(timeout=60)
        starts = [e for e in self.without_hold() if e.startswith("start")]
        self.assertEqual(starts, ["start quick", "start late", "start later"])

    def daily_after(self, seconds: int, newest: str) -> None:
        """The first daily stage started this long ago, and git says that master's newest commit is `newest`."""
        self.part("late")
        (self.dir / "gate").mkdir()
        (self.dir / "gate" / "part-started").write_text(f"{int(time.time()) - seconds}\n")
        (self.dir / "bin").mkdir()
        git = self.dir / "bin" / "git"
        git.write_text(f'#!/bin/sh\n[ "$1" = rev-parse ] && echo mine || printf "{newest}\\trefs/heads/master\\n"\n')
        git.chmod(0o755)
        path = os.environ["PATH"]
        os.environ["PATH"] = f"{self.dir / 'bin'}:{path}"
        self.addCleanup(os.environ.__setitem__, "PATH", path)

    def test_daily_stages_go_on_after_their_time_while_no_newer_commit_waits(self) -> None:
        self.daily_after(4200, newest="mine")
        late = self.launch("late", 100, settle="0")
        late.communicate(timeout=60)
        self.assertEqual(late.returncode, 0)

    def test_no_daily_stage_starts_after_the_limit_of_the_run(self) -> None:
        self.daily_after(9000, newest="mine")
        late = self.launch("late", 100, settle="0")
        late.communicate(timeout=60)
        self.assertEqual(late.returncode, 75)

    def test_a_newer_commit_does_not_stop_the_daily_stages_before_their_time(self) -> None:
        self.daily_after(4100, newest="other")
        late = self.launch("late", 100, settle="0")
        late.communicate(timeout=60)
        self.assertEqual(late.returncode, 0)

    def test_no_daily_stage_starts_once_its_time_is_over_and_a_newer_commit_waits(self) -> None:
        self.daily_after(4200, newest="other")
        os.environ["STAGE_TABLE_FILE"] = str(self.dir / "late.table")
        self.addCleanup(os.environ.pop, "STAGE_TABLE_FILE", None)
        late = self.launch("late", 100, settle="0")
        late.communicate(timeout=60)
        self.assertEqual(late.returncode, 75)
        self.assertFalse(self.log.exists(), "the stage started")
        self.assertIn("a later run plays it", (self.dir / "late.ended-early").read_text())
        quick = self.launch("quick", 100, settle="0")
        quick.communicate(timeout=60)
        self.assertEqual(quick.returncode, 0)

    def test_a_push_run_plans_lint_and_perf(self) -> None:
        self.assertIn("expected 768 MiB", self.plan_of("lint", ""))
        self.assertIn("expected 3264 MiB", self.plan_of("perf", ""))

    def test_the_default_budget_is_80_percent_of_the_8_gib_push_pod(self) -> None:
        env = {**os.environ, "MEMORY_GATE_DIR": str(self.dir / "gate"), "MEMORY_GATE_SETTLE": "0"}
        for name in ("MEMORY_POD_LIMIT_MIB", "MEMORY_EXPECTED_MIB", "MEMORY_GATE_PLAN", "MEMORY_CGROUP_DIR"):
            env.pop(name, None)
        env["MEMORY_CGROUP_DIR"] = str(self.dir)
        result = subprocess.run([str(SCRIPT), "lint", "true"], env=env, capture_output=True, text=True)
        self.assertIn("budget 6553 MiB", result.stderr)

    def test_a_stage_plans_no_less_than_half_the_recorded_times_of_its_files(self) -> None:
        root = SCRIPT.parents[2]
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

    def test_simulator_stages_that_fit_the_budget_all_run_at_once(self) -> None:
        # No fixed number of simulator stages: four of 200 MiB fit the budget of 800 MiB.
        started = [self.launch(label, 200) for label in ("sim", "sim-2", "sim-3", "sim-4")]
        for process in started:
            process.communicate(timeout=60)
        self.assertTrue(all(e.startswith("start") for e in self.events()[:4]), self.events())

    def test_the_hang_guard_does_not_run_while_a_stage_waits(self) -> None:
        # The guard is inside the gate's command (as in ci.yaml), so it starts only when the stage is admitted.
        gate = self.dir / "gate"
        gate.mkdir()
        other = gate / "run.other"
        other.write_text("999999\n")
        env = {
            **os.environ,
            "MEMORY_GATE_DIR": str(gate),
            "MEMORY_CGROUP_DIR": str(self.dir),
            "MEMORY_GATE_SETTLE": "0",
            "MEMORY_GATE_POLL": "0.2",
        }
        guarded = [str(SCRIPT), "sim-3", "timeout", "-s", "INT", "-k", "10", "2", "sleep", "0.5"]
        process = subprocess.Popen(guarded, env=env, stderr=subprocess.PIPE, text=True)
        self.addCleanup(stop, process)
        time.sleep(4)
        other.unlink()
        _, err = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 0, err)
        waited = re.search(r"memory plan of sim-3: .*waited (\d+) s", err)
        assert waited, err
        self.assertGreaterEqual(int(waited.group(1)), 3, err)

    def limited(
        self, command: str, kills: int = 0, docker_status: int = 0, **extra: str
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        """Run `sim-3` (planned 1,000 MiB) as ci-stages does, with a fake docker; also return the docker calls."""
        fake = self.dir / "bin" / "docker"
        fake.parent.mkdir(exist_ok=True)
        # `docker run` plays the script it was given, on a cgroup tree of files: the containers are under `docker`.
        (self.dir / "tree" / "docker").mkdir(parents=True, exist_ok=True)
        (self.dir / "tree" / "docker" / "memory.max").write_text("max\n")
        (self.dir / "proc-cgroup").write_text("0::/docker/abc\n")
        fake.write_text(
            f'''#!/bin/sh
[ "$1" = run ] || echo "$@" >>"{self.dir}/docker-calls"
[ {docker_status} -eq 0 ] || exit {docker_status}
if [ "$1" = run ]; then
    while [ "$1" != -c ]; do shift; done
    PATH= exec /bin/sh -c "$2" "$3" "$4" "$5" "{self.dir}/tree" "{self.dir}/proc-cgroup"
fi
'''
        )
        fake.chmod(0o755)
        (self.dir / "memory.events").write_text(f"low 0\noom {kills}\noom_kill {kills}\n")
        env = {
            **os.environ,
            "PATH": f"{fake.parent}:{os.environ['PATH']}",
            "MEMORY_GATE_DIR": str(self.dir / "gate"),
            "MEMORY_CGROUP_DIR": str(self.dir),
            "MEMORY_EXPECTED_MIB": "1000",
            "MEMORY_GATE_SETTLE": "0",
            "STAGE_TABLE_FILE": str(self.dir / "sim-3.table"),
            **extra,
        }
        if not env["STAGE_TABLE_FILE"]:
            del env["STAGE_TABLE_FILE"]
        result = subprocess.run([str(SCRIPT), "sim-3", "sh", "-c", command], env=env, capture_output=True, text=True)
        calls = self.dir / "docker-calls"
        return result, calls.read_text() if calls.exists() else ""

    def test_a_push_stage_gets_its_own_memory_limit(self) -> None:
        result, calls = self.limited("true")
        self.assertEqual(calls.splitlines()[0], "update --memory 2024m --memory-swap 2024m stage-sim-3")
        self.assertIn("memory limit of sim-3: 2024 MiB", result.stderr)

    def test_only_a_push_run_of_ci_stages_limits_a_container(self) -> None:
        self.assertEqual(self.limited("true", MEMORY_GATE_PLAN="pull-request")[1], "")
        shutil.rmtree(self.dir / "bin")
        self.assertEqual(self.limited("true", STAGE_TABLE_FILE="")[1], "")

    def test_a_stage_killed_at_its_own_limit_says_so(self) -> None:
        result, _ = self.limited("exit 1", kills=1)
        self.assertEqual(result.returncode, 1)
        self.assertIn("killed or crashed, out of memory at the stage's own limit of 2024 MiB", result.stderr)

    def test_a_gate_inside_another_stage_limits_no_container(self) -> None:
        # The `scripts` stage runs these tests with its own table file and the pod's dockerd in the environment. Their
        # fake `sim` and `sim-2` once set the real containers of those names to 1,224 MiB, and both were killed.
        self.assertEqual(self.limited("true", STAGE_TABLE_FILE=str(self.dir / "scripts.table"))[1], "")

    def test_a_kill_at_a_limit_that_something_else_set_names_that_limit(self) -> None:
        (self.dir / "memory.max").write_text(f"{1224 << 20}\n")
        self.assertIn("something else changed it to 1224 MiB", self.limited("exit 1", kills=1)[0].stderr)

    def test_a_kill_at_the_planned_limit_names_no_other_limit(self) -> None:
        (self.dir / "memory.max").write_text(f"{2024 << 20}\n")
        self.assertNotIn("something else", self.limited("exit 1", kills=1)[0].stderr)

    def test_a_failure_without_a_memory_kill_does_not_blame_memory(self) -> None:
        self.assertNotIn("out of memory", self.limited("exit 1")[0].stderr)

    def test_a_stage_runs_without_its_own_limit_when_docker_refuses(self) -> None:
        result, _ = self.limited("exit 1", kills=1, docker_status=1)
        self.assertEqual(result.returncode, 1)
        self.assertIn("not set, docker update failed", result.stderr)
        self.assertNotIn("own limit of", result.stderr)

    def cap(self) -> str:
        return (self.dir / "tree" / "docker" / "memory.max").read_text().strip()

    def test_the_stages_together_are_capped_below_the_pod(self) -> None:
        # Whatever the gate admits and however far the stages grow to their limits, their parent holds them to this.
        (self.dir / "tree").mkdir()
        (self.dir / "tree" / "memory.max").write_text(f"{8192 << 20}\n")
        result, _ = self.limited("true")
        self.assertEqual(self.cap(), str((8192 - 640) << 20))
        self.assertIn("memory cap of all stages together: 7552 MiB on /docker", result.stderr)

    def test_the_cap_takes_the_pod_limit_when_the_sidecar_names_none(self) -> None:
        self.limited("true", MEMORY_POD_LIMIT_MIB="4096", MEMORY_RESERVE_MIB="96")
        self.assertEqual(self.cap(), str(4000 << 20))

    def test_the_cap_is_written_once_a_run(self) -> None:
        self.limited("true")
        (self.dir / "tree" / "docker" / "memory.max").write_text("max\n")
        result, _ = self.limited("true")
        self.assertNotIn("memory cap of all stages", result.stderr)

    def test_a_kill_below_the_stages_own_limit_names_the_cap_of_all_stages(self) -> None:
        command = f"printf 'oom 0\\noom_kill 1\\n' >'{self.dir}/memory.events'; exit 1"
        result, _ = self.limited(command)
        self.assertIn("out of memory at the cap of all stages together", result.stderr)

    def test_one_stage_at_its_own_limit_still_fits_the_pod(self) -> None:
        # The budget is the most the plans add up to. dockerd, the ci-tools container and the waiting stages took up to
        # 500 MiB beside the stages.
        headroom = int(re.search(r"MEMORY_STAGE_HEADROOM_MIB:-(\d+)", SCRIPT.read_text())[1])  # type: ignore[index]
        self.assertLessEqual(8192 * 80 // 100 + headroom + 500, 8192)


if __name__ == "__main__":
    unittest.main()
