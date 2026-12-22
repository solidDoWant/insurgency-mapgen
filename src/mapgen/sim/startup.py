"""One line on stderr when each step of a run's startup starts and ends, with its seconds, so a long startup shows
where it is. Each step also goes to `setuptiming`, so `timing.jsonl` keeps it."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager

from mapgen.memory import memory_budget
from mapgen.sim import setuptiming


@contextmanager
def step(name: str, detail: str = "") -> Generator[None]:
    """Print `startup: <name> ...` now and `startup: <name> done in <seconds>s` at the end of the block (the line
    ends `failed` when the block raises)."""
    label = f"{name} ({detail})" if detail else name
    print(f"mapgen: startup: {label} ...", file=sys.stderr, flush=True)
    began = time.monotonic()
    outcome = "failed"
    try:
        yield
        outcome = "done"
    finally:
        seconds = time.monotonic() - began
        print(f"mapgen: startup: {label} {outcome} in {seconds:.1f}s", file=sys.stderr, flush=True)
        setuptiming.record(f"startup_{name}", seconds, detail or None)


class Ticker:
    """A progress line on stderr for a loop that can run long: calling it prints `done of total` when 30 seconds
    have passed since the last line (or since the ticker was made)."""

    INTERVAL = 30.0

    def __init__(self, what: str, clock: Callable[[], float] = time.monotonic) -> None:
        self._what, self._clock = what, clock
        self._last = clock()

    def __call__(self, done: int, total: int) -> None:
        now = self._clock()
        if now - self._last >= self.INTERVAL:
            self._last = now
            print(f"mapgen: startup: {self._what}: {done} of {total}", file=sys.stderr, flush=True)


WORKERS_ENV = "MAPGEN_WARM_WORKERS"
# Resident memory of one worker process on a real map, with room (a measured peak is 1.65 GiB).
WORKER_BYTES = 2 * 1024**3
MAX_AUTO_WORKERS = 8


def auto_workers(*, cores: int | None = None, budget: int | None = None) -> int:
    """How many worker processes the host can run now: the cores it may use, bounded by its free memory over
    `WORKER_BYTES` and by `MAX_AUTO_WORKERS`; at least 1. The environment variable `MAPGEN_WARM_WORKERS` names
    the number instead (tests set it to 1)."""
    named = os.environ.get(WORKERS_ENV)
    if named is not None:
        return max(1, int(named))
    cores = len(os.sched_getaffinity(0)) if cores is None else cores
    budget = memory_budget() if budget is None else budget
    return max(1, min(cores, budget // WORKER_BYTES, MAX_AUTO_WORKERS))
