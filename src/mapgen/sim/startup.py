"""One line on stderr when each step of a run's startup starts and ends, with its seconds, so a long startup shows
where it is. Each step also goes to `setuptiming`, so `timing.jsonl` keeps it."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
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
