"""A process pool that leaves no child process behind when its block fails.

`ProcessPoolExecutor.__exit__` waits for every worker. A worker that hangs, or a block that raises
or is interrupted, then keeps the pool, its parent and any pipe the parent holds open forever. This
pool waits on a clean exit; on any exception it cancels the queued work, kills the workers and reaps
them.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor


@contextlib.contextmanager
def kill_workers_on_failure(pool: ProcessPoolExecutor) -> Iterator[ProcessPoolExecutor]:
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
