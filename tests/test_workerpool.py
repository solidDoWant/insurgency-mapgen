"""The worker pool leaves no child process behind when its block fails."""

from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pytest

from mapgen.workerpool import kill_workers_on_failure


def _pid() -> int:
    return os.getpid()


def _hang() -> None:
    time.sleep(600)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _fail_with_hung_workers(pids: set[int]) -> None:
    context = multiprocessing.get_context("fork")
    with kill_workers_on_failure(ProcessPoolExecutor(2, mp_context=context)) as pool:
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
    with kill_workers_on_failure(ProcessPoolExecutor(2, mp_context=context)) as pool:
        results = list(pool.map(abs, [-1, -2, 3]))
    assert results == [1, 2, 3]
    assert not multiprocessing.active_children()
