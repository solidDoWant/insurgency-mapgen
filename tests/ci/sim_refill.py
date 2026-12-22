"""Whether a push run runs the simulator stages, or leaves them to a later push run.

    python3 -m tests.ci.sim_refill CACHE_DIR      (a `skip` line of ci.yaml's prepare command for each stage left out)

The simulator stages take over an hour and master has one push slot, so running them on each merge kept every result of
master waiting. Now a push run runs them about every 6.5 hours. That run tests every merge since the last one, and
refills their part of the golden cache (the saved JAX compiles), which the pull request runs start from.
`SIM_STAGES_PERIODIC: "1"` in ci.yaml turns this on; without it every push run runs every stage.

scripts/ci/stage-memory.sh stamps files in CACHE_DIR/sim-refill when a stage of a push run ends: `<stage>` for a
simulator stage and `any` for every stage. A run starts from a copy of the golden cache, so it sees the stamps of the
run that became the golden cache, not those of the run before it. The simulator stages run when both hold:
  - The oldest of their stamps is over MAX_AGE_S old.
  - The golden cache (`any`) is as old as WINDOW_S says, or older than IDLE_S (after quiet hours).
    The promoter in the cluster makes a golden cache at most every PROMOTE_INTERVAL_S. A refill that ends before that
    is never kept. And the run that starts right after a refill still gets the old golden cache; that one is then past
    the window, so it does not refill again. If a refill is lost, a later short run becomes the golden cache and the
    window opens again.
They also run when a stamp is missing or unreadable, or lies in the future.
Only the standard library: this runs before any environment exists.
"""

import os
import sys
import time
from pathlib import Path

from tests.ci import select_tests as st

SWITCH = "SIM_STAGES_PERIODIC"
REASON = "not tested in this run: a later push run tests these, about every 6.5 hours"
PROMOTE_INTERVAL_S = 3 * 3600
WINDOW_S = (PROMOTE_INTERVAL_S - 3600, PROMOTE_INTERVAL_S)
# Longer than the window's end plus any refill: by then no refill is waiting to become the golden cache.
IDLE_S = 6 * 3600
# The window opens about every 3 hours and a refill takes about 1.5 hours: with 4.5 hours the cache is replaced
# about every 6.5 hours.
MAX_AGE_S = 4.5 * 3600


def stages() -> list[str]:
    """The simulator stages that have a test file to run."""
    empty = set(st.empty_stages())
    return [s for s in st.SPLIT_STAGES if (s == "sim" or s.startswith("sim-")) and s not in empty]


def decide(stamps: Path, names: list[str], now: float) -> tuple[bool, str]:
    """Whether the simulator stages run, and why."""
    try:
        ages = {name: now - (stamps / name).stat().st_mtime for name in [*names, "any"]}
    except OSError as e:
        return True, f"no stamp: {e}"
    future = [name for name, age in ages.items() if age < 0]
    if future:
        return True, f"stamps in the future: {' '.join(future)}"
    golden = ages.pop("any")
    oldest = max(ages.values(), default=0.0)
    text = f"simulator cache {oldest / 3600:.1f} h old, golden cache {golden / 3600:.1f} h"
    kept = WINDOW_S[0] <= golden < WINDOW_S[1] or golden > IDLE_S
    return oldest > MAX_AGE_S and kept, text


def main(cache: str) -> None:
    if os.environ.get(SWITCH) != "1":
        return
    names = stages()
    run, why = decide(Path(cache) / "sim-refill", names, time.time())
    print(
        f"prepare: the simulator stages {'run' if run else 'are skipped'} ({why})",
        file=sys.stderr,
    )
    if not run:
        for name in names:
            print(f"{name} {REASON}")


if __name__ == "__main__":
    main(sys.argv[1])
