"""Ends a pytest process as soon as it has reported its results, and names what would keep it alive.

A thread that never stops, or a child process that still holds the stage's output pipe, keeps a
process alive at interpreter exit (the interpreter joins every non-daemon thread, and the stage waits
for the pipe to close). A stage whose tests all passed then runs until its hang guard. At the end of
the session this plugin lists the live non-daemon threads and child processes on stderr, kills the
child processes, and leaves at once. On the controller (or a run without xdist) leftovers also make
the exit status non-zero, so CI fails with the leftover's name. An xdist worker only reports them: the
controller already holds the worker's results when `pytest_unconfigure` runs.
"""

import contextlib
import multiprocessing
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

LEFTOVER_EXIT_STATUS = 3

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


def describe_leftovers() -> list[str]:
    """One line per live non-daemon thread and per child process."""
    lines = [
        f"thread {thread.name!r} (non-daemon, target {getattr(thread, '_target', None)!r})"
        for thread in threading.enumerate()
        if thread is not threading.main_thread() and not thread.daemon
    ]
    named = {child.pid: child.name for child in multiprocessing.active_children()}
    for pid in child_pids():
        try:
            command = (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            command = "?"
        lines.append(f"child process {pid} {named.get(pid, '')} {command.strip()[:200]}".replace("  ", " "))
    return lines


def kill_children() -> None:
    for pid in child_pids():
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
