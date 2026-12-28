"""A process pool that leaves no child process behind when its block fails.

`ProcessPoolExecutor.__exit__` waits for every worker. A worker that hangs, or a block that raises
or is interrupted, then keeps the pool, its parent and any pipe the parent holds open forever. This
pool waits on a clean exit; on any exception it cancels the queued work, kills the workers and reaps
them.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import signal
import sys
from collections.abc import Callable, Generator
from concurrent.futures import ProcessPoolExecutor
from typing import Any

_PR_SET_PDEATHSIG = 1
# From glibc's malloc.h.
_M_MMAP_THRESHOLD = -3
_M_ARENA_MAX = -8


def trim_heap() -> None:
    """Returns the allocator's free pages to the system. A compile leaves gigabytes of freed memory in glibc's
    arenas, which count as used until trimmed."""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):  # not glibc: nothing to return
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def keep_little_heap() -> None:
    """From now on this process returns most memory to the system when it frees it, for a pod with a small limit.

    glibc makes up to 8 heaps for each core, and each keeps what its threads freed: on a machine of 32 cores that is
    hundreds of MB after a compile of JAX. Two are enough. An array of 1 MB or more gets its own pages, which go back
    when it is freed. Without the setting, glibc raises that size up to 32 MB and keeps the smaller arrays."""
    with contextlib.suppress(OSError, AttributeError):  # not glibc
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(_M_ARENA_MAX, 2)
        libc.mallopt(_M_MMAP_THRESHOLD, 1 << 20)


@contextlib.contextmanager
def kill_workers_on_failure(pool: ProcessPoolExecutor) -> Generator[ProcessPoolExecutor]:
    """`pool`, as a context manager whose workers are killed if the block raises."""
    with pool:
        try:
            yield pool
        except BaseException:
            # `_processes` is the executor's only list of its workers; there is no public way to kill them.
            # Killed workers end the executor's wait, so the exit of `pool` returns at once.
            workers = list((getattr(pool, "_processes", None) or {}).values())
            for worker in workers:
                worker.kill()
            for worker in workers:
                worker.join()
            raise


def die_with_parent(parent_pid: int) -> None:
    """Pool initializer: the worker is killed when its parent process ends, however it ends.

    A forked worker inherits the read end of the pool's result pipe, so when the parent is killed (for
    example by the memory cap) a worker that is writing a result never sees the pipe close: it blocks
    for ever and keeps the parent's output pipe open.

    `parent_pid` is the pid of the process that made the pool, read before the worker started. The
    kernel signals the worker when the *thread* that started it exits, so the pool must be made and
    used from a thread that outlives its workers (the main thread, in this project). If the parent
    ended before the signal was set, no signal ever comes: the worker then exits at once. Linux only;
    where the signal cannot be set, the worker runs on without it.
    """
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        set_signal = libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL) == 0
    except (OSError, AttributeError):
        return
    if set_signal and os.getppid() != parent_pid:
        os._exit(1)


def _start_worker(parent_pid: int, initializer: Callable[..., object] | None, initargs: tuple[Any, ...]) -> None:
    die_with_parent(parent_pid)
    if initializer is not None:
        initializer(*initargs)


def worker_pool(
    executor: Callable[..., ProcessPoolExecutor], *args: Any, **kwargs: Any
) -> contextlib.AbstractContextManager[ProcessPoolExecutor]:
    """`executor(*args, **kwargs)` as a context manager, with workers that end when this process ends and
    that are killed if the block raises. `executor` is `ProcessPoolExecutor`, taken as an argument so
    a module's own name for it stays the one a test can replace. An `initializer` in `kwargs` still runs."""
    initializer = kwargs.pop("initializer", None)
    initargs = kwargs.pop("initargs", ())
    pool = executor(*args, initializer=_start_worker, initargs=(os.getpid(), initializer, initargs), **kwargs)
    return kill_workers_on_failure(pool)
