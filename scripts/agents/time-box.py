#!/usr/bin/env python3
"""Prints how much of a worker session's time box is left. The scheduler names this script in the prompt.

Time in which a capped run (pytest-capped.sh, run-capped.sh) waits for a slot or goes does not count, here or on the
test runner. The whole session still ends after twice the time box at the latest.

The scheduler sets MAPGEN_TIME_BOX to `START MINUTES` (START in seconds since 1970) and MAPGEN_RUN_TIMES to the file
in which the runs note their start and end.
"""

from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheduler import spans_s  # noqa: E402


def report(start: float, minutes: int, runs: float, now: float) -> str:
    """The report for a box of `minutes` that began at `start`, with `runs` seconds of runs until `now`."""
    end = min(start + minutes * 60 + runs, start + 2 * minutes * 60)
    text = f"{(now - start) / 60:.0f} minutes since the start, {runs / 60:.0f} of them with a test or other capped run."
    if now >= end:
        return f"The time box is over. {text}"
    return f"Time box: {(end - now) / 60:.0f} minutes left, until {dt.datetime.fromtimestamp(end, dt.timezone.utc):%H:%M} UTC. {text}"


def main() -> int:
    box = os.environ.get("MAPGEN_TIME_BOX")
    if not box:
        print("time-box: this session has no time box (MAPGEN_TIME_BOX is not set)", file=sys.stderr)
        return 2
    start, minutes = map(int, box.split())
    times = Path(os.environ.get("MAPGEN_RUN_TIMES", ""))
    now = time.time()
    print(report(start, minutes, spans_s(times, now) if times.is_file() else 0, now))
    return 0


if __name__ == "__main__":
    sys.exit(main())
