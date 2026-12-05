"""The report reduces each chunk of simulated rounds as it is played, so memory does not grow with the rounds."""

import random
import tracemalloc
from collections.abc import Iterator

from mapgen.sim.calibrate import distributions, merge_distributions, ranking_metrics, reduce_chunk
from mapgen_trace.record import RoundRecord

CHUNK = 8
CHUNKS = 10
CELLS = 2000


def make_chunk(seed: int) -> list[RoundRecord]:
    rng = random.Random(seed)
    return [
        RoundRecord(
            tuple((rng.uniform(-500, 500), rng.uniform(-500, 500)) for _ in range(CELLS)),
            tuple(rng.uniform(1, 300) for _ in range(40)),
            tuple((rng.uniform(-500, 500), rng.uniform(-500, 500)) for _ in range(30)),
            tuple(rng.uniform(10, 200) for _ in range(3)),
            rng.choice([None, 50.0]),
        )
        for _ in range(CHUNK)
    ]


def chunks() -> Iterator[list[RoundRecord]]:
    for i in range(CHUNKS):
        yield make_chunk(i)


def test_reduced_chunks_give_the_same_distributions_and_metrics_as_all_rounds_at_once() -> None:
    everything = [r for c in chunks() for r in c]
    parts, slim = [], []
    for c in chunks():
        part, kept = reduce_chunk(c)
        parts.append(part)
        slim += kept
    assert merge_distributions(parts) == distributions(everything)
    assert ranking_metrics(slim) == ranking_metrics(everything)


def test_reducing_chunks_keeps_memory_far_below_holding_every_round() -> None:
    tracemalloc.start()
    held = [r for c in chunks() for r in c]
    held_peak = tracemalloc.get_traced_memory()[1]
    del held
    tracemalloc.stop()

    tracemalloc.start()
    parts, slim = [], []
    for c in chunks():
        part, kept = reduce_chunk(c)
        parts.append(part)
        slim += kept
    reduce_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    # The held peak grows with the rounds; the reduced peak holds one chunk and the counts, so it scales
    # with the chunk size. With 12 chunks it must stay under a third.
    assert reduce_peak < held_peak / 3
