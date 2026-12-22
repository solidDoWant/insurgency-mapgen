#!/usr/bin/env python3
"""Tests for master-sim-run.py. Run: python3 scripts/agents/master-sim-run_test.py"""

import contextlib
import fcntl
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location("master_sim_run", Path(__file__).with_name("master-sim-run.py"))
msr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(msr)

# Stands in for pytest: the file's name says what happens. It notes its start and its end.
FAKE = """
import os, signal, sys, time
name = sys.argv[1]
home = os.environ["FAKE_HOME"]
def note(what):
    with open(home + "/order", "a") as f:
        f.write(f"{what} {name}\\n")
note("start")
first = not os.path.exists(f"{home}/seen-{name}")
open(f"{home}/seen-{name}", "w").close()
def fail(killed):
    with open(os.environ["MAPGEN_FAILED_TESTS_FILE"], "a") as f:
        f.write(f"FAILED {name}::test_a\\n")
    if killed:
        os.kill(os.getpid(), signal.SIGKILL)
    note("end")
    sys.exit(1)
if "slow" in name:
    time.sleep(0.4)
if "red" in name or ("flaky" in name and first):
    fail(killed="shot" in name)
if "empty" in name:
    sys.exit(5)
if "silent" in name:
    sys.exit(3)
if "killed" in name or ("lost-once" in name and first):
    os.kill(os.getpid(), signal.SIGKILL)
if "hang" in name:
    time.sleep(60)
note("end")
"""


class FreeQueue:
    """Starts up to `size` files at once."""

    def __init__(self, size=1):
        self.size, self.most = size, 0

    def take(self, running, left):
        self.most = max(self.most, running)
        return left > 0 and running < self.size


class Runs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for patch in (
            mock.patch.dict(os.environ, {"FAKE_HOME": tmp.name}),
            mock.patch.object(msr, "available_memory", lambda: 100 * msr.GIB),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_files(self, costs, queue=None, commit="c1", keys=None):
        run = msr.Run(
            commit,
            costs,
            keys or {f: f"key-{f}" for f in costs},
            self.home,
            queue or FreeQueue(),
            [sys.executable, "-c", FAKE],
            poll_seconds=0.01,
        )
        state = run()
        result = json.loads((self.home / "results" / f"{commit}.json").read_text())
        self.assertEqual(result["state"], state)
        return state, result["files"]

    def order(self, what="start"):
        return [line.split()[1] for line in (self.home / "order").read_text().splitlines() if line.startswith(what)]

    def test_the_longest_file_starts_first(self):
        state, files = self.run_files({"a": 1, "b": 30, "c": 5})
        self.assertEqual(state, "success")
        self.assertEqual(self.order(), ["b", "c", "a"])
        self.assertEqual({f["state"] for f in files.values()}, {"passed"})

    def test_a_file_that_passed_is_skipped_until_its_key_changes(self):
        self.run_files({"a": 1, "b": 1})
        _, files = self.run_files({"a": 1, "b": 1}, keys={"a": "key-a", "b": "new"})
        self.assertEqual(self.order(), ["a", "b", "b"])
        self.assertEqual(files["a"], {"state": "proved"})
        self.assertEqual(files["b"]["state"], "passed")

    def test_a_pass_counts_for_a_day(self):
        self.run_files({"a": 1})
        old = time.time() - msr.PASS_SECONDS - 60
        os.utime(self.home / "passed" / "key-a", (old, old))
        self.assertEqual(self.run_files({"a": 1})[1]["a"]["state"], "passed")
        self.assertEqual(self.run_files({"a": 1})[1]["a"], {"state": "proved"})

    def test_a_file_that_fails_twice_is_red_and_runs_again_next_time(self):
        state, files = self.run_files({"red": 1, "a": 1})
        self.assertEqual(state, "failure")
        self.assertEqual(files["red"]["state"], "failed")
        self.assertEqual(files["red"]["tests"], ["red::test_a"])
        self.assertEqual(files["a"]["state"], "passed")
        self.assertEqual(self.order(), ["red", "red", "a"] if "red" < "a" else ["a", "red", "red"])
        self.assertTrue(list((self.home / "logs" / "c1").glob("red.2.log")))
        self.assertEqual(self.run_files({"red": 1, "a": 1})[1]["red"]["state"], "failed")

    def test_a_file_that_passes_the_second_time_is_green_and_counted(self):
        state, files = self.run_files({"flaky": 1})
        self.assertEqual(state, "success")
        self.assertEqual(files["flaky"]["state"], "flaky")
        self.assertEqual(files["flaky"]["first"]["tests"], ["flaky::test_a"])
        self.assertEqual((self.home / "flaky.tsv").read_text().split("\t")[1:3], ["c1", "flaky::test_a"])

    def test_a_file_without_a_result_never_counts_as_passed(self):
        for name, reason in (("empty", "no test ran"), ("killed", "SIGKILL"), ("silent", "status 3")):
            with self.subTest(name):
                state, files = self.run_files({name: 1})
                self.assertEqual((state, files[name]["state"]), ("error", "no-result"))
                self.assertIn(reason, files[name]["reason"])
                self.assertFalse((self.home / "passed" / f"key-{name}").exists())

    def test_a_file_that_hangs_is_stopped_at_its_limit(self):
        with mock.patch.object(msr, "LIMIT", 0.5):
            began = time.monotonic()
            state, files = self.run_files({"hang": 1})
        self.assertLess(time.monotonic() - began, 20)
        self.assertEqual(state, "error")
        self.assertIn("after its limit", files["hang"]["reason"])

    def test_a_test_that_failed_before_its_file_was_killed_is_counted_as_flaky(self):
        files = self.run_files({"flaky-shot": 1})[1]
        self.assertEqual((files["flaky-shot"]["state"], files["flaky-shot"]["first"]["state"]), ("flaky", "no-result"))
        self.assertIn("flaky-shot::test_a", (self.home / "flaky.tsv").read_text())

    def test_a_file_that_passes_after_a_try_without_a_result_is_not_flaky(self):
        state, files = self.run_files({"lost-once": 1})
        self.assertEqual((state, files["lost-once"]["state"]), ("success", "passed"))
        self.assertIn("SIGKILL", files["lost-once"]["first"]["reason"])
        self.assertFalse((self.home / "flaky.tsv").exists())

    def test_failed_tests_decide_over_files_without_a_result(self):
        self.assertEqual(self.run_files({"red": 1, "empty": 1})[0], "failure")

    def test_the_result_is_on_disk_while_the_run_goes_on(self):
        seen = []
        path = self.home / "results" / "c1.json"

        class Queue(FreeQueue):
            def take(self, running, left):
                seen.append(json.loads(path.read_text()))
                return super().take(running, left)

        self.run_files({"a": 2, "b": 1}, Queue())
        self.assertEqual({r["state"] for r in seen}, {"running"})
        self.assertIn(["a"], [list(r["files"]) for r in seen])

    def test_no_file_starts_while_memory_is_low(self):
        queue = FreeQueue(4)
        free = msr.MEMORY_RESERVE + 2 * msr.MEMORY_PER_FILE  # enough for two young processes
        with mock.patch.object(msr, "available_memory", lambda: free):
            self.assertEqual(self.run_files({f"slow{i}": 1 for i in range(4)}, queue)[0], "success")
        self.assertEqual(queue.most, 2)

    def test_old_results_and_keys_are_removed(self):
        self.run_files({"a": 1})
        old = time.time() - (msr.KEEP_DAYS + 1) * 86400
        os.utime(self.home / "passed" / "key-a", (old, old))
        os.utime(self.home / "logs" / "c1", (old, old))
        (self.home / "jax").mkdir()
        for name, at in (("old", old), ("new", time.time())):
            (self.home / "jax" / name).write_text("code")
            os.utime(self.home / "jax" / name, (at, at))
        msr.prune(self.home)
        self.assertEqual(list((self.home / "passed").iterdir()) + list((self.home / "logs").iterdir()), [])
        self.assertTrue((self.home / "results" / "c1.json").exists())
        self.assertEqual([p.name for p in (self.home / "jax").iterdir()], ["new"])


ROOT = Path(__file__).resolve().parents[2]
PINNED = "tests/sim/test_parity_guard.py"  # one of SIM_PINNED_TESTS in tests/ci/select_tests.py


class Trees(unittest.TestCase):
    """The whole script on another checkout, with a fake uv and pytest."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.tree = self.home / "tree"
        for name, text in {
            "Makefile": "UNIT_TESTS_IN_SPLIT_DIRS := tests/sim/test_unit.py\n",
            "tests/conftest.py": "",
            "tests/sim/test_a.py": "from tests.sim import helper\n",
            "tests/sim/test_b.py": "",
            "tests/sim/test_unit.py": "",
            "tests/sim/test_parity_guard.py": "",
            "src/mapgen/sim/core.py": "",
            "tests/sim/test_paused.py": "",
            "tests/sim/helper.py": "",
            "tests/paused_model_tests.txt": "tests/sim/test_paused.py  # later\n",
            "uv.lock": "",
            ".gitignore": ".venv\n",
            ".venv/pyvenv.cfg": "version_info = 3.12.1\n",
        }.items():
            path = self.tree / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        for path, text in (
            (self.home / "bin" / "uv", "#!/bin/sh\n"),
            (
                self.tree / ".venv" / "bin" / "pytest",
                '#!/bin/sh\nfor last; do :; done; echo "$PWD $last" >>"$HOME/ran"\n',
            ),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(0o755)
        (self.home / "meminfo").write_text("MemAvailable: 60000000 kB\n")
        self.git("init", "-q")
        self.commit = self.save()

    def git(self, *args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        done = msr.subprocess.run(["git", *identity, *args], cwd=self.tree, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    def save(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "x")
        return self.git("rev-parse", "HEAD")

    def test_other_python_or_pytest_settings_rerun_every_file(self):
        self.assertEqual(len(self.script(self.commit)[1]), 3)
        self.assertEqual(self.script(self.commit)[1], [])
        (self.tree / ".venv/pyvenv.cfg").write_text("version_info = 3.12.2\n")
        self.assertEqual(len(self.script(self.commit)[1]), 3)

    def start(self):
        """Starts the script with a test file that hangs; returns it and the process ID of that file."""
        pytest = self.tree / ".venv" / "bin" / "pytest"
        # It ends by itself too, in case this test is killed before its cleanup.
        pytest.write_text('#!/usr/bin/env bash\necho $$ >>"$HOME/pids"; read -rt 60 <>"$HOME/fifo"\n')
        os.mkfifo(self.home / "fifo")
        self.addCleanup(self.end_tests)
        script = msr.subprocess.Popen(self.command(self.commit), env=self.environment(), stderr=msr.subprocess.DEVNULL)
        self.addCleanup(script.wait)
        self.addCleanup(script.kill)
        for _ in range(500):
            if pids := self.started_tests():
                return script, pids[0]
            time.sleep(0.02)
        self.fail("no file started")

    def started_tests(self):
        try:
            return [int(line) for line in (self.home / "pids").read_text().splitlines(True) if line.endswith("\n")]
        except FileNotFoundError:
            return []

    def end_tests(self):
        """A killed script leaves its files running."""
        for pid in self.started_tests():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, msr.signal.SIGKILL)

    def test_a_stopped_run_stops_its_tests_and_a_second_run_does_not_start_beside_it(self):
        script, test = self.start()
        done, ran = self.script(self.commit)
        self.assertEqual((done.returncode, ran), (1, []))
        self.assertIn("another run is going", done.stderr)
        script.terminate()
        self.assertEqual(script.wait(20), 128 + msr.signal.SIGTERM)
        for _ in range(200):
            if not Path(f"/proc/{test}").exists() or ") Z " in Path(f"/proc/{test}/stat").read_text():
                break
            time.sleep(0.02)
        else:
            self.fail("the test goes on")
        self.assertEqual(list((self.home / ".cache/mapgen-test-queue").glob("run-*")), [])

    def environment(self):
        env = {
            **os.environ,
            "HOME": str(self.home),
            "PATH": f"{self.home}/bin:{os.environ['PATH']}",
            "PYTEST_REMOTE_MEMINFO": str(self.home / "meminfo"),
        }
        env.pop("MASTER_SIM_DIR", None)
        return env

    def command(self, *args):
        return [sys.executable, SPEC.origin, "--tree", str(self.tree), *args]

    def script(self, *args):
        (self.home / "ran").unlink(missing_ok=True)
        done = msr.subprocess.run(self.command(*args), env=self.environment(), capture_output=True, text=True)
        ran = (self.home / "ran").read_text().splitlines() if (self.home / "ran").exists() else []
        self.assertTrue(all(line.startswith(f"{self.tree} ") for line in ran), ran)
        return done, sorted(line.split()[1] for line in ran)

    def result(self, commit):
        return json.loads((self.home / ".cache/master-sim/results" / f"{commit}.json").read_text())

    def test_it_runs_the_files_of_ci_and_a_change_reruns_only_what_it_reaches(self):
        done, ran = self.script(self.commit)
        self.assertEqual(
            (done.returncode, ran), (0, ["tests/sim/test_a.py", "tests/sim/test_b.py", PINNED]), done.stderr
        )
        self.assertFalse(self.result(self.commit)["partial"])
        (self.tree / "tests/sim/helper.py").write_text("X = 1\n")
        newer = self.save()
        self.assertEqual(self.script(newer)[1], ["tests/sim/test_a.py"])
        self.assertEqual(self.result(newer)["files"]["tests/sim/test_b.py"], {"state": "proved"})
        self.assertEqual(list((self.home / ".cache/mapgen-test-queue").glob("run-*")), [])

    def test_any_simulator_source_reruns_the_pinned_tests(self):
        self.script(self.commit)
        (self.tree / "src/mapgen/sim/core.py").write_text("X = 1\n")
        self.assertEqual(self.script(self.save())[1], [PINNED])

    def test_another_checkout_never_writes_into_masters_compiled_programs(self):
        pytest = self.tree / ".venv" / "bin" / "pytest"
        pytest.write_text('#!/bin/sh\necho code >"$JAX_COMPILATION_CACHE_DIR/program"\n')
        self.script(self.commit)
        self.assertFalse((self.home / ".cache/master-sim/jax").exists())
        self.assertTrue((self.home / ".cache/jax-tests/program").exists())

    def test_a_run_of_its_own_checkout_uses_masters_compiled_programs_and_shares_them_at_the_end(self):
        for source in (Path(SPEC.origin), *(ROOT / "tests" / "ci").glob("*.py")):
            copy = self.tree / source.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(source.read_bytes())
        pytest = self.tree / ".venv" / "bin" / "pytest"
        pytest.write_text(
            '#!/bin/sh\necho code >"$JAX_COMPILATION_CACHE_DIR/program"; ls "$HOME/.cache/jax-tests" >>"$HOME/ran"\n'
        )
        commit = self.save()
        (self.home / ".cache/jax-tests").mkdir(parents=True)
        own = [sys.executable, str(self.tree / Path(SPEC.origin).relative_to(ROOT)), commit, "tests/sim/test_a.py"]
        done = msr.subprocess.run(own, env=self.environment(), capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.home / "ran").read_text(), "")  # nothing is shared while the tests run
        for folder in ("master-sim/jax", "jax-tests"):
            self.assertEqual((self.home / ".cache" / folder / "program").read_text(), "code\n")

    def test_the_programs_of_master_are_copied_without_replacing_any(self):
        source, target = self.home / "from", self.home / "to"
        source.mkdir()
        (source / "new").write_text("master")
        (source / "both").write_text("master")
        target.mkdir()
        (target / "both").write_text("other")
        msr.share_programs(source, target)
        self.assertEqual({p.name: p.read_text() for p in target.iterdir()}, {"new": "master", "both": "other"})

    def test_a_run_of_given_files_is_partial(self):
        done, ran = self.script(self.commit, "tests/sim/test_b.py")
        self.assertEqual((done.returncode, ran), (0, ["tests/sim/test_b.py"]), done.stderr)
        self.assertTrue(self.result(self.commit)["partial"])
        self.assertIn("no such file", self.script(self.commit, "tests/sim/test_gone.py")[0].stderr)

    def test_it_refuses_a_checkout_that_is_not_the_commit(self):
        (self.tree / "tests/sim/test_b.py").write_text("X = 1\n")
        done, ran = self.script(self.commit)
        self.assertEqual((done.returncode, ran), (1, []))
        self.assertIn("not a clean checkout", done.stderr)
        self.save()
        self.assertIn("not a clean checkout", self.script(self.commit)[0].stderr)


class SharesTheQueue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.queue = msr.Queue(self.dir / "queue", self.dir / "scopes")
        self.addCleanup(self.queue.close)

    def ticket(self, name, cost, held=True):
        path = self.dir / "queue" / name
        path.write_text(f"{cost} /wt: tests\n")
        if held:
            f = open(path)
            self.addCleanup(f.close)
            fcntl.flock(f, fcntl.LOCK_EX)
        return path

    def cost(self):
        return int(self.queue.ticket.read_text().split()[0])

    def test_it_uses_every_cpu_while_nobody_waits_and_its_share_when_a_run_does(self):
        self.assertTrue(self.queue.take(13, 5))
        self.assertFalse(self.queue.take(14, 5))
        self.ticket("wait-5.77", 3)
        self.assertFalse(self.queue.take(10, 5))
        self.assertTrue(self.queue.take(9, 5))

    def test_it_runs_its_share_beside_other_runs_and_no_more_when_they_use_the_rest(self):
        self.ticket("run-5.77", 3)
        self.ticket("run-6.78", 5)
        self.assertTrue(self.queue.take(9, 20))
        self.assertFalse(self.queue.take(10, 20))
        self.assertFalse(self.queue.take(9, 0))

    def test_its_ticket_leaves_cpus_to_agents_runs_whatever_it_runs(self):
        for running, left, cost in ((0, 50, 6), (14, 5, 6), (8, 0, 6), (3, 0, 3), (0, 2, 2)):
            self.queue.take(running, left)
            self.assertEqual(self.cost(), cost)

    def test_tickets_of_ended_runs_do_not_count(self):
        self.ticket("run-5.77", 14, held=False)
        self.ticket("wait-6.78", 3, held=False)
        self.assertTrue(self.queue.take(12, 5))

    def test_a_run_counts_as_its_live_workers(self):
        self.ticket("run-5.77", 3)
        scope = self.dir / "scopes" / "mapgen-pytest-77.scope"
        scope.mkdir(parents=True)
        worker = msr.subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60) #exec(eval(sys.stdin.readline"]
        )
        self.addCleanup(worker.wait)
        self.addCleanup(worker.kill)
        for _ in range(100):
            if msr.XDIST_WORKER in Path(f"/proc/{worker.pid}/cmdline").read_bytes():
                break
            time.sleep(0.02)
        (scope / "cgroup.procs").write_text(f"{os.getpid()}\n{worker.pid}\n")
        self.assertTrue(self.queue.take(12, 5))
        self.assertFalse(self.queue.take(13, 5))

    def test_agents_runs_see_its_share(self):
        """run-queue.sh reads the ticket: with 6 of 14 taken, runs of 8 start and no more."""
        self.queue.take(0, 50)
        script = f'source "{Path(__file__).with_name("run-queue.sh")}"; _run_queue_turn "$1" none 14 "$2"'
        for cost, code in (("8", 0), ("9", 1)):
            done = msr.subprocess.run(["bash", "-c", script, "bash", str(self.dir / "queue"), cost])
            self.assertEqual(done.returncode, code, cost)


if __name__ == "__main__":
    unittest.main()
