#!/usr/bin/env python3
"""Prints how much mypy cache a CI stage starts with and when it was last written.

mypy rechecks only what changed since its cache was written, so a stage whose cache is a day of commits
old rechecks most of the tree. The line in the log tells a slow mypy run with a cold or old cache from
one that got slower by itself.

Usage: scripts/ci/mypy-cache-state.py CACHE_DIR
"""

import sys
import time
from pathlib import Path


def describe(cache: Path, now: float) -> str:
    files = [p for p in cache.rglob("*") if p.is_file()] if cache.is_dir() else []
    if not files:
        return f"mypy cache {cache}: empty, mypy checks every file"
    size = sum(p.stat().st_size for p in files)
    newest = max(p.stat().st_mtime for p in files)
    hours = (now - newest) / 3600
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(newest))
    return f"mypy cache {cache}: {size / 2**20:.0f} MiB in {len(files)} files, last written {stamp} ({hours:.1f} h ago)"


if __name__ == "__main__":
    print(describe(Path(sys.argv[1]), time.time()), flush=True)
