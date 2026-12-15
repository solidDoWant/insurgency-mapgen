"""The worker pool leaves no child process behind when its block fails."""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from mapgen.workerpool import worker_pool


def _pid() -> int:
    return os.getpid()


def _hang() -> None:
    time.sleep(600)


def _alive(pid: int) -> bool:
    """Whether `pid` runs: a zombie (state Z) that nobody has reaped yet is dead."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        # The process can end between the open and the read of its /proc entry (ESRCH).
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _fail_with_hung_workers(pids: set[int]) -> None:
    context = multiprocessing.get_context("fork")
    with worker_pool(ProcessPoolExecutor, 2, mp_context=context) as pool:
        pids.update(pool.submit(_pid).result() for _ in range(4))
        pool.submit(_hang)
        pool.submit(_hang)
        time.sleep(0.5)
        raise RuntimeError("boom")


def test_a_failed_block_kills_hung_workers_and_leaves_no_children() -> None:
    pids: set[int] = set()
    with pytest.raises(RuntimeError, match="boom"):
        _fail_with_hung_workers(pids)
    assert not multiprocessing.active_children()
    assert not [pid for pid in pids if _alive(pid)]


def test_a_clean_block_returns_the_results() -> None:
    context = multiprocessing.get_context("fork")
    with worker_pool(ProcessPoolExecutor, 2, mp_context=context) as pool:
        results = list(pool.map(abs, [-1, -2, 3]))
    assert results == [1, 2, 3]
    assert not multiprocessing.active_children()


_PARENT = """
import multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from mapgen.workerpool import worker_pool

def pid():
    return os.getpid()

if __name__ == "__main__":
    with worker_pool(ProcessPoolExecutor, 2, mp_context=multiprocessing.get_context("fork")) as pool:
        pids = {pool.submit(pid).result() for _ in range(8)}
        print(*pids, flush=True)
        time.sleep(600)
"""


def test_forked_workers_end_when_their_parent_is_killed() -> None:
    parent = subprocess.Popen([sys.executable, "-c", _PARENT], stdout=subprocess.PIPE, text=True)
    try:
        assert parent.stdout is not None
        pids = [int(p) for p in parent.stdout.readline().split()]
        assert pids
        assert all(_alive(pid) for pid in pids)
        parent.kill()
        parent.wait()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and any(_alive(pid) for pid in pids):
            time.sleep(0.1)
        assert not [pid for pid in pids if _alive(pid)]
    finally:
        parent.kill()
        parent.wait()


def test_a_worker_whose_parent_ended_before_the_signal_was_set_exits_at_once() -> None:
    code = "from mapgen.workerpool import die_with_parent; die_with_parent(1); print('ran on')"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 1
    assert "ran on" not in done.stdout
