"""Play the rounds of one seed in several processes and join the results as if one batch had played them.

The rounds are split into contiguous runs, one per process. Each run is a batch whose first row is its
first round (`Batch(first_round=...)`), so every round keeps the generator `SeedSequence(seed).spawn(...)[i]`
and its policies keep their seeds: the joined result does not depend on the number of processes.

The job is a callable `(first_round, rounds) -> documents`: it builds and plays one batch and returns
its JSON documents (the batch's, the checkpoint rules', ...), each with a `rounds` list in round order.
The documents are joined by position: the first run's document, with every run's `rounds` in order.
Workers are forked, so the job (with its simulator map and collision mesh) is not copied through pickle.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor

from mapgen.workerpool import die_with_parent, kill_workers_on_failure

Document = dict[str, object]
RoundsJob = Callable[[int, int], Sequence[Document]]

# The job of a forked worker, set by the pool's initializer.
_installed: dict[str, RoundsJob] = {}


def _install(job: RoundsJob) -> None:
    die_with_parent()
    _installed["job"] = job


def _run(first: int, rounds: int) -> list[Document]:
    return list(_installed["job"](first, rounds))


def split(rounds: int, parts: int) -> list[tuple[int, int]]:
    """(first round, rounds) of each run: contiguous, in order, sizes differing by at most one."""
    parts = max(1, min(parts, rounds))
    size, extra = divmod(rounds, parts)
    runs, first = [], 0
    for i in range(parts):
        count = size + (1 if i < extra else 0)
        runs.append((first, count))
        first += count
    return runs


def play_split(job: RoundsJob, *, rounds: int, processes: int | None = None) -> list[Document]:
    """Play `rounds` rounds with `job`, split over `processes` processes (default: one per CPU)."""
    if rounds < 1:
        raise ValueError("a split needs at least one round")
    runs = split(rounds, processes or os.cpu_count() or 1)
    if len(runs) == 1:
        results = [list(job(0, rounds))]
    else:
        context = multiprocessing.get_context("fork")
        with kill_workers_on_failure(
            ProcessPoolExecutor(len(runs), mp_context=context, initializer=_install, initargs=(job,))
        ) as pool:
            results = list(pool.map(_run, *zip(*runs, strict=True)))
    joined = []
    for d, first in enumerate(results[0]):
        document = dict(first)
        merged: list[object] = []
        for run in results:
            part = run[d]["rounds"]
            assert isinstance(part, list)
            merged.extend(part)
        document["rounds"] = merged
        joined.append(document)
    return joined
