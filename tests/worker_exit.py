"""Ends a pytest process as soon as it has reported its results, and names what would keep it alive.

A thread that never stops, or a child process that still holds the stage's output pipe, keeps a
process alive at interpreter exit (the interpreter joins every non-daemon thread, and the stage waits
for the pipe to close). A stage whose tests all passed then runs until its hang guard. At the end of
the session this plugin lists the live non-daemon threads and child processes on stderr, kills the
child processes, and leaves at once. On the controller (or a run without xdist) leftovers also make
the exit status non-zero, so CI fails with the leftover's name. An xdist worker only reports them: the
controller already holds the worker's results when `pytest_unconfigure` runs. The multiprocessing helper
processes are not leftovers, and `MAPGEN_LEFTOVER_ALLOW` (see below) names other patterns to ignore.
"""

import contextlib
import multiprocessing
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

LEFTOVER_EXIT_STATUS = 3

# Comma-separated regular expressions (`re.search`) matched against a thread's name or a child's command line:
# what matches is not a leftover. Use it when a new false positive would otherwise stop a stage.
ALLOW_ENV = "MAPGEN_LEFTOVER_ALLOW"
# The helpers multiprocessing starts for spawn and forkserver contexts; they end when their parent ends.
HELPER_MARKERS = ("multiprocessing.resource_tracker", "multiprocessing.forkserver")

# How long to wait for the command line of a child that has only just started.
COMMAND_WAIT_SECONDS = 0.5

_state = {"status": 0, "leftovers": False}


def child_pids() -> list[int]:
    """Direct children of this process, from /proc (empty where /proc is missing)."""
    me = os.getpid()
    found: list[int] = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            stat = (entry / "stat").read_text()
            # Fields after the ")" that closes the command name: state, then ppid.
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if ppid == me:
            found.append(int(entry.name))
    return sorted(found)


def is_allowed(text: str) -> bool:
    """True for a child the interpreter itself starts for multiprocessing (it exits with its parent), and for
    anything that matches a pattern in `MAPGEN_LEFTOVER_ALLOW`."""
    if any(marker in text for marker in HELPER_MARKERS):
        return True
    patterns = [part for part in os.environ.get(ALLOW_ENV, "").split(",") if part.strip()]
    return any(re.search(part.strip(), text) for part in patterns)


def child_command(pid: int) -> str:
    """The command line of `pid`. It is empty for a moment while the kernel starts the program, so an empty one is
    read again for a short time; it stays empty for a child that has ended."""
    deadline = time.monotonic() + COMMAND_WAIT_SECONDS
    while True:
        try:
            raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
        except OSError:
            return "?"
        if raw or time.monotonic() >= deadline:
            return raw.replace(b"\0", b" ").decode(errors="replace").strip()
        time.sleep(0.01)


def leftover_children() -> dict[int, str]:
    """Child processes that are not allowed, by pid, with their command line."""
    found = {pid: child_command(pid) for pid in child_pids()}
    return {pid: command for pid, command in found.items() if not is_allowed(command)}


def describe_leftovers() -> list[str]:
    """One line per live non-daemon thread and per child process that is not allowed."""
    lines = [
        f"thread {thread.name!r} (non-daemon, target {getattr(thread, '_target', None)!r})"
        for thread in threading.enumerate()
        if thread is not threading.main_thread() and not thread.daemon and not is_allowed(thread.name)
    ]
    named = {child.pid: child.name for child in multiprocessing.active_children()}
    for pid, command in leftover_children().items():
        lines.append(f"child process {pid} {named.get(pid, '')} {command[:200]}".replace("  ", " "))
    return lines


def kill_children() -> None:
    for pid in leftover_children():
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    _state["status"] = int(exitstatus)
    leftovers = describe_leftovers()
    if not leftovers:
        return
    _state["leftovers"] = True
    sys.stderr.write("LEFTOVERS at the end of the pytest session (they would keep the stage alive):\n")
    for line in leftovers:
        sys.stderr.write(f"  {line}\n")
    kill_children()
    if not hasattr(session.config, "workerinput") and exitstatus == 0:
        _state["status"] = LEFTOVER_EXIT_STATUS


def pytest_unconfigure(config: pytest.Config) -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_state["status"])
