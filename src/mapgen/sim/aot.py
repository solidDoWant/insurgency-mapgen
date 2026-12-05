"""Compile several lowered JAX programs ahead of their first run, in parallel threads sized from the free memory.

XLA releases the GIL while it compiles, so threads compile at the same time. How many run at once is
`compile_concurrency`: the cores, the programs, and the memory budget divided by the memory one compile needs, and
at least one. The memory one compile needs is measured on the first compile, which runs alone; the budget is read
again before each later compile starts. Each compiled program is kept and run later, so the memory XLA plans for
running the first one (`planned`) also counts: on a GPU the host's peak memory does not see it."""

from __future__ import annotations

import concurrent.futures
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

from mapgen.memory import peak_bytes

MIB: Final = 1024 * 1024
# The least memory one compile is counted as needing: the measured growth of the process peak is zero when an
# earlier step already set a higher peak.
COMPILE_FLOOR: Final = 256 * MIB


@dataclass(frozen=True)
class Program:
    """A lowered program to compile: its name for the log, and its `jax.stages.Lowered`."""

    name: str
    lowered: Any


def compile_concurrency(*, cores: int, programs: int, budget: int, estimate: int) -> int:
    """How many compiles run at once: the fewest of `cores`, `programs` and the compiles `budget` bytes hold at
    `estimate` bytes each, and at least one."""
    return max(1, min(cores, programs, budget // max(estimate, 1)))


def _cores() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def compile_all(
    programs: Sequence[Program],
    *,
    budget: Callable[[], int],
    log: Callable[[str], None],
    cores: int | None = None,
    planned: Callable[[Any], int] | None = None,
) -> list[Any]:
    """Compile each program and return the compiled executables in the programs' order.

    The first compile runs alone. The estimate for the others is the largest of its growth of the process's peak
    memory, `planned(<its compiled program>)` when given, and `COMPILE_FLOOR`. Before each later compile starts,
    the budget is read again and the concurrency is `compile_concurrency` of it; a compile starts only while
    fewer than that are running. Logs the budget, the estimate and the concurrency, `compiling <name>` before
    each compile and `compiled <name> in Ns` with the peak memory of the process after it."""
    if not programs:
        return []
    cores = _cores() if cores is None else cores
    out: list[Any] = [None] * len(programs)
    lock = threading.Lock()

    def one(i: int) -> None:
        program = programs[i]
        with lock:
            log(f"compiling {program.name}")
        began = time.perf_counter()
        compiled = program.lowered.compile()
        out[i] = compiled
        with lock:
            log(f"compiled {program.name} in {time.perf_counter() - began:.1f}s, peak RSS {peak_bytes() // MIB} MiB")

    before = peak_bytes()
    one(0)
    estimate = max(peak_bytes() - before, 0 if planned is None else planned(out[0]), COMPILE_FLOOR)
    pending = list(range(1, len(programs)))
    if not pending:
        return out
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(cores, len(pending)))) as pool:
        running: set[concurrent.futures.Future[None]] = set()
        while pending or running:
            free = budget()
            width = compile_concurrency(
                cores=cores, programs=len(pending) + len(running), budget=free, estimate=estimate
            )
            with lock:
                log(
                    f"compile ahead: budget {free // MIB} MiB, {estimate // MIB} MiB per compile estimated, "
                    f"{width} at once"
                )
            while pending and len(running) < width:
                running.add(pool.submit(one, pending.pop(0)))
            done, running = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                future.result()
    return out
