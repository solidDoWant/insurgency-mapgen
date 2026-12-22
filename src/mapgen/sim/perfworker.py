"""One side of `mapgen.sim.perfcompare`: plays the benchmarks of one source tree, a turn each time it is asked.

It runs as a script, `python -P perfworker.py CHECKOUT`, with the interpreter of the tree that compares, so both sides
have the same libraries. Of the other tree it uses only `BENCHES`, `REPETITIONS` and `FIXTURE_BSP` of its
`mapgen.sim.perfbench`. Each line of standard input is a request, and each gets one line of JSON:

* `prepare NAME PLAYS`: builds the benchmark for at most PLAYS plays and answers the seconds one play took, or null
  when this tree has no such benchmark;
* `play N`: plays N times and answers the rate.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path


def main(checkout: Path) -> None:
    # Whatever the benchmarks print goes to standard error, so it cannot mix with the answers.
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.path[:0] = [str(checkout / "src"), str(checkout / "packages" / "mapgen-trace" / "src")]
    from mapgen.sim import perfbench  # noqa: PLC0415

    if not Path(perfbench.__file__).is_relative_to(checkout):
        raise SystemExit(f"the benchmarks come from {perfbench.__file__}, not from {checkout}")
    benches = {bench.name: bench for bench in perfbench.BENCHES}
    play: Callable[[], float] | None = None
    for line in sys.stdin:
        request, *rest = line.split()
        answer: float | None = None
        if request == "prepare":
            play = None
            gc.collect()
            if rest[0] in benches:
                # `prepare` builds this many inputs, and plays one more to compile.
                perfbench.REPETITIONS = int(rest[1]) + 1  # ty: ignore[invalid-assignment]
                play = benches[rest[0]].prepare(perfbench.FIXTURE_BSP)
                started = time.perf_counter()
                play()
                answer = time.perf_counter() - started
        elif play is not None:
            work = 0.0
            started = time.perf_counter()
            for _ in range(int(rest[0])):
                work += play()
            answer = work / (time.perf_counter() - started)
        print(json.dumps(answer), file=answers, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
