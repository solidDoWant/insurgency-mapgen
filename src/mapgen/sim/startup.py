"""One line on stderr when each step of a run's startup starts and ends, with its seconds, so a long startup shows
where it is. Each step also goes to `setuptiming`, so `timing.jsonl` keeps it."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from mapgen.sim import setuptiming


@contextmanager
def step(name: str, detail: str = "") -> Iterator[None]:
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
