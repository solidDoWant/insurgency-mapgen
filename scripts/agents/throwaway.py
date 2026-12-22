"""Throwaway checkouts for the checks a worker runs before a hand-back (changed-lines.py, mutate.py).

The checks never touch the worker's branch, index or files. `snapshot` makes a commit of the working tree (uncommitted and
untracked files included) that no branch points to, `merge_with_master` merges it with the current origin/master, and
`checkout` puts a commit into a git worktree of its own under ~/.cache/mapgen-throwaway (MAPGEN_THROWAWAY_DIR overrides it).
A checkout is removed when the check ends, also on TERM, INT and HUP. After a KILL the next check removes it.

The directories have fixed names, so that the test runner reuses its copy and its environment.
"""

import contextlib
import ctypes
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

IDENTITY = {
    f"GIT_{role}_{key}": value
    for role in ("AUTHOR", "COMMITTER")
    for key, value in (("NAME", "throwaway"), ("EMAIL", "throwaway@localhost"))
}
# Names of the caller's own environment or repository: with these, a run in the checkout would change or read the caller's.
NOT_INHERITED = (
    "VIRTUAL_ENV",
    "UV_PROJECT_ENVIRONMENT",
    "UV_NO_SYNC",
    "PYTHONPATH",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_WORK_TREE",
)
# What a run prints while it waits in the queue of the test runner (run-queue.sh), and when that wait is over.
# The first wording is that of worktrees with an older run-queue.sh.
RUNNER_WAITS = re.compile(r"^pytest-remote: (?:all \d+ run slots are busy|no free run slot)", re.M)
RUNNER_WAIT_ENDS = re.compile(
    r"^pytest-remote: (?:running on the test runner|.*running the tests on this machine)", re.M
)
PYTEST_FAILED, PYTEST_INTERRUPTED, PYTEST_NO_TESTS = 1, 2, 5


class CheckError(Exception):
    """The check cannot run; the message says why."""


def git(root, *args, env=None, data=None, ok=(0,)):
    done = subprocess.run(
        ["git", *args], cwd=root, env={**os.environ, **IDENTITY, **(env or {})}, input=data, capture_output=True
    )
    if done.returncode not in ok:
        raise CheckError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()[-500:]}")
    return done.stdout.decode(errors="surrogateescape")


def repo_root():
    return Path(git(Path.cwd(), "rev-parse", "--show-toplevel").strip())


def _commit(root, tree, *parents):
    options = [option for parent in parents for option in ("-p", parent)]
    return git(root, "commit-tree", tree, *options, "-m", "throwaway").strip()


def snapshot(root):
    """HEAD, or a commit of the working tree on top of it when that differs."""
    head = git(root, "rev-parse", "HEAD").strip()
    with tempfile.TemporaryDirectory() as directory:
        index = Path(directory) / "index"
        own = Path(root, git(root, "rev-parse", "--git-path", "index").strip())
        if own.exists():
            shutil.copy2(own, index)
        env = {"GIT_INDEX_FILE": str(index)}
        git(root, "add", "-A", env=env)
        tree = git(root, "write-tree", env=env).strip()
    return head if tree == git(root, "rev-parse", "HEAD^{tree}").strip() else _commit(root, tree, head)


def with_files(root, commit, files):
    """A commit on top of `commit` in which each path of `files` has the given bytes."""
    with tempfile.TemporaryDirectory() as directory:
        env = {"GIT_INDEX_FILE": str(Path(directory) / "index")}
        git(root, "read-tree", commit, env=env)
        for path, content in files.items():
            blob = git(root, "hash-object", "-w", "--stdin", data=content).strip()
            entry = git(root, "ls-tree", commit, "--", path)
            mode = entry.split()[0] if entry else "100644"
            git(root, "update-index", "--add", "--cacheinfo", f"{mode},{blob},{path}", env=env)
        return _commit(root, git(root, "write-tree", env=env).strip(), commit)


class Merge:
    """The working tree of `root` merged with the current origin/master."""

    def __init__(self, root):
        self.root = root
        git(root, "fetch", "-q", "origin", "+refs/heads/master:refs/remotes/origin/master")
        self.master = git(root, "rev-parse", "origin/master").strip()
        head = git(root, "rev-parse", "HEAD").strip()
        branch = snapshot(root)
        base = git(root, "merge-base", branch, self.master).strip()
        diff = git(root, "diff", "--no-ext-diff", base, branch).encode(errors="surrogateescape")
        # The same for the same change after a clean rebase, so a reviewer can tell whether the output still holds.
        self.change = (git(root, "patch-id", "--stable", data=diff).split() or ["none"])[0][:12]
        dirty = "" if branch == head else " with uncommitted changes"
        self.title = f"{head[:10]}{dirty} (change {self.change}) merged with origin/master {self.master[:10]}"
        lines = git(
            root, "merge-tree", "--write-tree", "--name-only", "--no-messages", self.master, branch, ok=(0, 1)
        ).splitlines()
        conflicts = sorted(set(filter(None, lines[1:])))
        if conflicts:
            raise CheckError(
                f"MERGE CONFLICT: {self.title} conflicts in {', '.join(conflicts)}. Rebase first; no test ran."
            )
        self.commit = _commit(root, lines[0], self.master, branch)


def _base():
    base = Path(os.environ.get("MAPGEN_THROWAWAY_DIR") or Path.home() / ".cache" / "mapgen-throwaway")
    base.mkdir(parents=True, exist_ok=True)
    return base.resolve()


def _take(lock):
    handle = lock.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _remove(root, path):
    # The worktree may belong to another clone, which `git worktree remove` refuses.
    subprocess.run(["git", "worktree", "remove", "--force", str(path)], cwd=root, capture_output=True)
    shutil.rmtree(path, ignore_errors=True)


def sweep(root):
    """Remove the checkouts that a killed check left behind: those whose lock nobody holds."""
    base = _base()
    for lock in base.glob("*.lock"):
        path = lock.with_suffix("")
        if path.exists() and (handle := _take(lock)):
            with handle:
                _remove(root, path)


@contextlib.contextmanager
def checkout(root, commit):
    """The path of a new worktree at `commit`, removed at the end."""
    sweep(root)
    base = _base()
    name = f"{Path(root).name}-{zlib.crc32(str(root).encode())}"
    number, handle = 0, None
    while handle is None:
        number += 1
        path = base / f"{name}-{number}"
        handle = _take(base / f"{path.name}.lock")
    with handle:
        try:
            _remove(root, path)
            git(root, "worktree", "add", "-q", "--force", "--detach", str(path), commit)
            yield path
        finally:
            _remove(root, path)


def move_to(path, commit):
    """Put another commit into a checkout.

    Python (for its .pyc files) and rsync (for the test runner) take a file with the same size and the same second of
    change as unchanged, so a one-character mutation could be tested with the code of the run before it. Each changed file
    therefore gets a time that belongs to its commit.
    """
    changed = git(path, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=d", "HEAD", commit).split("\0")
    git(path, "checkout", "-q", "--force", "--detach", commit)
    stamp = 1_000_000_000 + int(commit[:7], 16)
    for name in filter(None, changed):
        os.utime(Path(path, name), (stamp, stamp), follow_symlinks=False)


def raise_on_signals():
    """TERM, INT and HUP end the program through its `finally` blocks."""

    def stop(number, _frame):
        for each in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(each, signal.SIG_IGN)
        sys.exit(128 + number)

    for each in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(each, stop)


def test_command(args):
    """A shell test (`x_test.sh`) runs with bash, everything else is arguments of pytest."""
    if args and args[0].endswith(".sh"):
        return ["bash", *args]
    return ["./scripts/agents/pytest-capped.sh", *args]


_libc = ctypes.CDLL(None, use_errno=True)
_PR_SET_PDEATHSIG = 1


class Run:
    """A test command in a checkout, with its output in a file."""

    def __init__(self, path, args, log):
        self.log = Path(log)
        env = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
        env["COLUMNS"] = "400"
        # run-queue.sh writes here when its wait on this machine starts and ends.
        self.queue = Path(f"{log}.queue")
        env["RUN_QUEUE_WAITS"] = str(self.queue)
        command = test_command(args)
        self.started = time.monotonic()
        with self.log.open("wb") as output:
            self.process = subprocess.Popen(
                command,
                cwd=path,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                # A killed check must not leave its tests running.
                preexec_fn=lambda: _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM),
            )

    def waits(self):
        """True while the run is in the queue of this machine or of the test runner."""
        entries = [line.split() for line in self.queue.read_text().splitlines()] if self.queue.exists() else []
        ended = {tuple(entry[:2]) for entry in entries if len(entry) == 3}
        if any(len(entry) == 2 and tuple(entry) not in ended for entry in entries):
            return True
        output = self.output()
        last_wait = max((match.start() for match in RUNNER_WAITS.finditer(output)), default=-1)
        return last_wait > max((match.start() for match in RUNNER_WAIT_ENDS.finditer(output)), default=-1)

    def seconds(self):
        """How long the tests run, without the wait for a run slot."""
        if self.waits():
            self.started = time.monotonic()
        return time.monotonic() - self.started

    def output(self):
        return self.log.read_text(errors="replace")

    def stop(self):
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()


SUMMARY = re.compile(r"^(?:\d+ \w+(?:, )?)+ in \d|^no tests (?:ran|collected)")


def summary_line(output):
    """Pytest's closing line (`3 failed, 9 passed in 4.2s`), or the last line of another test."""
    lines = [line.strip("= ") for line in output.splitlines() if line.strip("= ")]
    return ([line for line in lines if SUMMARY.match(line)] or lines or ["no output"])[-1]


def default_tests(root, merge):
    """The test files that the change adds or edits, without the paused ones."""
    paused_file = Path(root, "tests/paused_model_tests.txt")
    paused = (
        {line.split("#")[0].strip() for line in paused_file.read_text().splitlines()} if paused_file.exists() else set()
    )
    changed = git(root, "diff", "--name-only", "--diff-filter=d", merge.master, merge.commit).splitlines()
    tests = [f for f in changed if f.endswith(".py") and (Path(f).name.startswith("test_") or f.endswith("_test.py"))]
    return [f for f in tests if f not in paused]


def run_to_end(path, args):
    """(exit code, output) of the tests; the output is also printed as it comes."""
    with tempfile.TemporaryDirectory() as directory:
        run = Run(path, args, Path(directory) / "log")
        try:
            with run.log.open(errors="replace") as log:
                while run.process.poll() is None:
                    sys.stderr.write(log.read())
                    sys.stderr.flush()
                    time.sleep(0.2)
                sys.stderr.write(log.read())
            return run.process.returncode, run.output()
        finally:
            run.stop()
