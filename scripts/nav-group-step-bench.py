"""Time one level-0 step on maps without a hull field with the nav ground read in groups of episodes
(`lax.map`, the training setting) against all episodes at once (`vmap`).

For each batch size and each form it prints, as one JSON line, the median step time over the repeats (after a
warm-up step), the peak device memory when the backend reports it, and `fits: false` when the program fails to
run (out of memory). Run it on the GPU host, one batch size at a time is fine:

    ./scripts/agents/run-capped.sh uv run --locked python scripts/nav-group-step-bench.py --batch 1024,16384

Each path is forced through `level0env.NAV_BUDGET_BYTES`, which the step reads when it is traced, and the line
says which one ran (`path`).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import jax

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config


def _peak_bytes() -> int | None:
    stats = jax.devices()[0].memory_stats()
    return None if not stats else int(stats.get("peak_bytes_in_use", 0))


def _measure(batch: int, grouped: bool, repeats: int) -> dict[str, object]:
    # The step reads the budget when it is traced: 1 byte forces the grouped read, an unreachable one forces the full.
    level0env.NAV_BUDGET_BYTES = 1 if grouped else 2**62
    jax.clear_caches()  # the step is traced once per program: a kept trace would ignore the new budget
    result: dict[str, object] = {
        "batch": batch,
        "path": "grouped" if grouped else "full",
        "nav_group": level0env.NAV_GROUP,
        "device": jax.devices()[0].platform,
    }
    try:
        config = Level0Config(batch=batch, episode_seconds=2.0, min_areas=256, min_degree=21)
        state, obs = level0env.reset(jax.random.key(0), config)
        action = level0env.scripted_policy(obs, jax.random.key(1))
        step = jax.jit(level0env.step)
        jax.block_until_ready(step(state, action))
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            jax.block_until_ready(step(state, action))
            times.append(time.perf_counter() - start)
        result.update(fits=True, median_step_seconds=statistics.median(times), peak_bytes=_peak_bytes())
    except Exception as error:  # an out-of-memory run is the answer, not a failure of the script
        result.update(fits=False, error=type(error).__name__ + ": " + str(error)[:200])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", default="1024,16384", help="comma-separated batch sizes")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    budget = level0env.NAV_BUDGET_BYTES
    for batch in (int(b) for b in args.batch.split(",")):
        for grouped in (True, False):
            print(json.dumps(_measure(batch, grouped, args.repeats), sort_keys=True), flush=True)
    level0env.NAV_BUDGET_BYTES = budget


if __name__ == "__main__":
    main()
