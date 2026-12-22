#!/usr/bin/env python3
"""Runs simulator tests on the test runner for one commit, one pytest process per test file.

    master-sim-run.py [--tree DIR] COMMIT [FILE...]      inside the dev shell of DIR

DIR (default: the checkout of this script) is a clean checkout of COMMIT. With --tree, this script's own checkout
decides which files are proven and what is saved, so the tested commit cannot change that.

Without FILE it runs the simulator test files of CI: tests/sim and the few files outside it that play the simulator,
and the smoke tests, without the paused ones. The longest start first.

- A file that passed before with the same inputs is skipped (the key of tests/ci/result_cache.py). A pass is saved as
  soon as the file ends, so a run that was stopped goes on where it was. A pass counts for a day, so every file really
  runs once a day.
- A file that fails or gives no result (its time limit, a kill, no tests) runs once more in a new process. When it
  passes then and a test had failed before, it is `flaky`: the run stays green, and the failed tests go to flaky.tsv. A
  file without a result in both runs never counts as passed.
- It shares the 14 CPUs with the agents' runs. It runs SHARE files at a time, and more on idle CPUs while no run waits.
  Its ticket in the queue of run-queue.sh takes only HOLD CPUs, so agents' runs start while its long files go on. The
  CPU weight of its unit (master-sim.py) is lower than theirs: they come first, and it gets what they leave. No file
  starts while memory is low.

All files are in ~/.cache/master-sim (MASTER_SIM_DIR):

- results/COMMIT.json, written after each file. `state` is `running` until the end, then `success`, `failure` (failed
  tests) or `error` (files without a result). `partial` is true when only given files ran.
- logs/COMMIT/, the output of the files that did not pass
- passed/ (the keys), seconds.json and flaky.tsv
- jax/, the compiled programs of the runs without --tree. The entries are code that later runs execute, so only these
  runs of master's code write there. At their end the new entries are copied to ~/.cache/jax-tests, which every other
  run uses.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPUS = int(os.environ.get("PYTEST_REMOTE_CPUS", "14"))
SHARE = int(os.environ.get("MASTER_SIM_SHARE", "10"))
HOLD = int(os.environ.get("MASTER_SIM_HOLD", "6"))
PYTEST_ARGS = ["-p", "no:xdist", "-q", "--timeout=900"]
# The settings of the CI stages that can change what a test does or how much memory it takes.
ENV = {
    "MAPGEN_HULL_LINK_WORKERS": "1",
    "MALLOC_ARENA_MAX": "2",
    "MALLOC_TRIM_THRESHOLD_": "131072",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
}
GIB = 1 << 30
MEMORY_RESERVE = 8 * GIB
MEMORY_PER_FILE = 3 * GIB
SETTLE_SECONDS = 60  # a process younger than this may not have taken its memory yet
# Seconds one file may run. A test that hangs ends at pytest's own limit above. After a change to core simulator code a
# file compiles its programs again and can take many times its usual time.
LIMIT = 3600
KEEP_DAYS = 7
PASS_SECONDS = 24 * 3600
XDIST_WORKER = b"exec(eval(sys.stdin.readline"


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def available_memory(path=None):
    text = Path(path or os.environ.get("PYTEST_REMOTE_MEMINFO", "/proc/meminfo")).read_text()
    return int(re.search(r"^MemAvailable:\s+(\d+) kB", text, re.M).group(1)) * 1024


class Queue:
    """This run's place in the queue of the agents' runs (scripts/agents/run-queue.sh)."""

    def __init__(self, folder, scopes, what="simulator tests"):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.scopes, self.what = folder, scopes, what
        self.ticket = folder / f"run-0.{os.getpid()}"
        with self._locked():
            self.file = open(self.ticket, "w+")
            fcntl.flock(self.file, fcntl.LOCK_EX)
            self._write(0)

    def _locked(self):
        lock = open(self.folder / "lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        return lock

    def _write(self, cost):
        # In place and in one write: other runs read the first number at any time.
        os.pwrite(self.file.fileno(), f"{cost:<4d} {self.what}\n".encode(), 0)

    def _held(self, ticket):
        """Whether the run of a ticket lives. Stale tickets are left to run-queue.sh."""
        try:
            with open(ticket) as f:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except FileNotFoundError:
            return False
        return False

    def _cost(self, ticket):
        """As run_queue_cost in pytest-remote-inner.sh: the ticket's CPUs, or its live xdist workers when fewer."""
        try:
            first = ticket.read_text().split(" ", 1)[0]
        except OSError:
            return 0
        cost = int(first) if first.isdigit() else 3
        workers = 0
        try:
            for pid in (self.scopes / f"mapgen-pytest-{ticket.suffix[1:]}.scope" / "cgroup.procs").read_text().split():
                try:
                    workers += XDIST_WORKER in Path("/proc", pid, "cmdline").read_bytes()
                except OSError:
                    continue
        except OSError:
            pass
        return min(cost, workers) if workers else cost

    def take(self, running, left):
        """Whether one more file may start now, with `running` files going and `left` waiting. Updates the ticket."""
        with self._locked():
            others = sum(self._cost(t) for t in self.folder.glob("run-*") if t != self.ticket and self._held(t))
            waiters = any(self._held(t) for t in self.folder.glob("wait-*"))
            start = left > 0 and (running < SHARE or (not waiters and running + others < CPUS))
            self._write(min(HOLD, running + left))
            return start

    def close(self):
        self.ticket.unlink(missing_ok=True)
        self.file.close()


class File:
    """One running test file."""

    def __init__(self, name, attempt, command, limit, logs, tree):
        self.name, self.attempt, self.limit = name, attempt, limit
        self.log = logs / f"{name.replace('/', '.')}.{attempt}.log"
        self.failed_ids = self.log.with_suffix(".failed")
        self.failed_ids.unlink(missing_ok=True)
        env = {**os.environ, "MAPGEN_FAILED_TESTS_FILE": str(self.failed_ids)}
        self.started = time.monotonic()
        self.timed_out = False
        with open(self.log, "wb") as out:
            self.process = subprocess.Popen(
                [*command, name],
                cwd=tree,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
            )

    def poll(self):
        """None while it runs, then its outcome."""
        seconds = time.monotonic() - self.started
        if seconds > self.limit:
            self.timed_out = True
            self.kill()
        pid, status, usage = os.wait4(self.process.pid, 0 if self.timed_out else os.WNOHANG)
        if pid == 0:
            return None
        self.kill()  # what the file left behind
        code = os.waitstatus_to_exitcode(status)
        self.process.returncode = code
        failed = []
        if self.failed_ids.is_file():
            failed = [
                line.split(" ", 1)[-1].strip() for line in self.failed_ids.read_text().splitlines() if line.strip()
            ]
            self.failed_ids.unlink()
        reason = ""
        if self.timed_out:
            state, reason = "no-result", f"stopped after its limit of {self.limit:.0f} s"
        elif code == 0:
            state = "passed"
        elif code == 5:
            state, reason = "no-result", "no test ran"
        elif code < 0:
            state, reason = "no-result", f"killed by {signal.Signals(-code).name}"
        elif failed:
            state = "failed"
        else:
            state, reason = "no-result", f"pytest ended with status {code} and named no failed test"
        if state == "passed":
            self.log.unlink()
        return {
            "state": state,
            "seconds": round(seconds, 1),
            "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 1),
            "peak_mib": usage.ru_maxrss // 1024,
            **({"tests": sorted(set(failed))} if failed else {}),
            **({"reason": reason} if reason else {}),
        }

    def kill(self):
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Run:
    def __init__(self, commit, costs, keys, home, queue, command, poll_seconds=0.5, tree=ROOT, partial=False):
        self.queue, self.command, self.poll_seconds, self.keys = queue, command, poll_seconds, keys
        self.costs, self.commit, self.tree = costs, commit, tree
        self.passed = home / "passed"
        self.logs = home / "logs" / commit
        self.result_file = home / "results" / f"{commit}.json"
        self.seconds_file = home / "seconds.json"
        self.flaky_file = home / "flaky.tsv"
        for folder in (self.passed, self.result_file.parent, self.logs):
            folder.mkdir(parents=True, exist_ok=True)
        self.files = {}
        self.result = {
            "commit": commit,
            "state": "running",
            "started": now(),
            "partial": partial,
            "total": len(costs),
            "files": self.files,
        }

    def save(self):
        self.result["updated"] = now()
        write_json(self.result_file, self.result)

    def proved(self, name):
        try:
            return time.time() - (self.passed / self.keys[name]).stat().st_mtime < PASS_SECONDS
        except FileNotFoundError:
            return False

    def finish_file(self, file, outcome):
        """Records an outcome. True when the file must run again."""
        first = file.first if file.attempt == 2 else None
        if outcome["state"] == "passed":
            (self.passed / self.keys[file.name]).write_text(file.name + "\n")
            seconds = read_json(self.seconds_file)
            seconds[file.name] = outcome["seconds"]
            write_json(self.seconds_file, seconds)
            if first:
                outcome["first"] = first
            if first and first.get("tests"):  # also when it was stopped after a test had failed
                outcome["state"] = "flaky"
                with open(self.flaky_file, "a") as f:
                    for test in first["tests"]:
                        f.write(f"{now()}\t{self.commit}\t{test}\t{first.get('reason', '')}\n")
        elif not first:
            return True
        else:
            outcome["first"] = first
        self.files[file.name] = outcome
        self.save()
        return False

    def __call__(self):
        waiting = []
        for name in sorted(self.costs, key=lambda f: (-self.costs[f], f)):
            if self.proved(name):
                self.files[name] = {"state": "proved"}
            else:
                waiting.append((name, None))
        self.save()
        running = []
        try:
            self.run_files(waiting, running)
        finally:
            # A stopped run leaves no test behind: the queue would not count it.
            for file in running:
                file.kill()
        states = {f["state"] for f in self.files.values()}
        self.result["state"] = "failure" if "failed" in states else "error" if "no-result" in states else "success"
        self.result["finished"] = now()
        self.save()
        return self.result["state"]

    def run_files(self, waiting, running):
        while waiting or running:
            for file in list(running):
                outcome = file.poll()
                if outcome is None:
                    continue
                running.remove(file)
                print(
                    f"{file.name}: {outcome['state']} in {outcome['seconds']} s {outcome.get('reason', '')}".strip(),
                    flush=True,
                )
                if self.finish_file(file, outcome):
                    waiting.insert(0, (file.name, outcome))
            young = sum(time.monotonic() - f.started < SETTLE_SECONDS for f in running)
            memory = available_memory() >= MEMORY_RESERVE + MEMORY_PER_FILE * (young + 1)
            # `take` also lowers the ticket as files end, so it is asked in any case.
            if self.queue.take(len(running), len(waiting) if memory else 0):
                name, first = waiting.pop(0)
                file = File(name, 2 if first else 1, self.command, LIMIT, self.logs, self.tree)
                file.first = first
                running.append(file)
            else:
                time.sleep(self.poll_seconds)


def prune(home):
    old = time.time() - KEEP_DAYS * 86400
    for path in [p for folder in ("passed", "results", "logs", "jax") for p in home.glob(f"{folder}/*")]:
        if path.stat().st_mtime < old:
            shutil.rmtree(path) if path.is_dir() else path.unlink()


def share_programs(source, target):
    """Copies the compiled programs that the target does not have. Under another name first: a run may read there."""
    target.mkdir(parents=True, exist_ok=True)
    present = set(os.listdir(target))
    for path in source.iterdir():
        if path.is_file() and path.name not in present and not path.name.startswith("."):
            temporary = target / f".new-{os.getpid()}"
            shutil.copyfile(path, temporary)
            temporary.replace(target / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tree", type=Path, default=ROOT)
    parser.add_argument("commit")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    tree = args.tree.resolve()
    home = Path(os.environ.get("MASTER_SIM_DIR", Path.home() / ".cache" / "master-sim"))
    home.mkdir(parents=True, exist_ok=True)
    only_one = open(home / "lock", "a")
    try:
        fcntl.flock(only_one, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("master-sim-run: another run is going")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree, capture_output=True, text=True).stdout.strip()
    changed = subprocess.run(["git", "status", "--porcelain"], cwd=tree, capture_output=True, text=True).stdout
    if head != args.commit or changed:
        # The saved keys and the result would name a commit that was not tested.
        sys.exit(f"master-sim-run: {tree} is not a clean checkout of {args.commit}\n{changed}")
    prune(home)
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, lambda number, _: sys.exit(128 + number))
    os.environ.update(ENV)
    shared = Path.home() / ".cache" / "jax-tests"
    programs = home / "jax" if tree == ROOT else shared
    programs.mkdir(parents=True, exist_ok=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(programs)
    subprocess.run(["uv", "sync", "--locked", "-q"], cwd=tree, check=True)
    sys.path.insert(0, str(ROOT))
    os.chdir(tree)
    from tests.ci import result_cache, select_tests, sim_groups, stage_closure

    stage_closure.ROOT = tree
    names = args.files or sim_groups.simulator_files(tree)
    if missing := [f for f in names if not (tree / f).is_file()]:
        sys.exit(f"master-sim-run: no such file in {args.commit}: {' '.join(missing)}")
    table = {**read_json(tree / "tests" / "ci" / "file_seconds.json"), **read_json(home / "seconds.json")}
    costs = {f: sim_groups.cost(tree, f, table) for f in names}
    # Float results can differ between CPU types.
    cpu = re.search(r"^model name.*$", Path("/proc/cpuinfo").read_text(), re.M)
    python = (tree / ".venv" / "pyvenv.cfg").read_text()
    setup = json.dumps([PYTEST_ARGS, ENV, re.findall(r"^version.*$", python, re.M), cpu and cpu.group()])
    sources = sorted((tree / select_tests.SIM_SOURCE_PREFIX).rglob("*"))
    simulator = "".join(
        f"{p.relative_to(tree)}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in sources if p.is_file()
    )

    def key(file):
        # The import graph misses what the pinned tests read of the simulator, so every source file counts.
        extra = simulator if file in select_tests.SIM_PINNED_TESTS else ""
        return hashlib.sha256(f"{setup}\n{result_cache.key(file)}\n{extra}".encode()).hexdigest()

    scopes = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice")
    command = [str(tree / ".venv" / "bin" / "pytest"), *PYTEST_ARGS]
    queue = Queue(Path.home() / ".cache" / "mapgen-test-queue", scopes, f"{tree}: master-sim-run {args.commit[:12]}")
    try:
        state = Run(
            args.commit, costs, {f: key(f) for f in names}, home, queue, command, tree=tree, partial=bool(args.files)
        )()
    finally:
        queue.close()
    if programs != shared:
        share_programs(programs, shared)
    print(f"master-sim-run: {args.commit[:12]} {state}")
    return 0 if state == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
