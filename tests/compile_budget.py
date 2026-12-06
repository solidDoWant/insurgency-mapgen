"""Per-test JAX compile seconds: the top list, the saved baseline and the budget check.

`tests/conftest.py` feeds the seconds in from JAX's monitoring events. The baseline is a JSON file in the
JAX cache folder, so the golden cache of the last good master run carries it to pull request runs.
"""

from __future__ import annotations

import json
from pathlib import Path

TOP_COUNT = 10


def merge_seconds(into: dict[str, float], other: dict[str, float]) -> None:
    """Add the seconds of `other` (one xdist worker) to `into`."""
    for test, seconds in other.items():
        into[test] = into.get(test, 0.0) + seconds


def top_lines(seconds: dict[str, float], count: int = TOP_COUNT) -> list[str]:
    """The `count` tests with the most compile seconds, most first; ties are in test-name order."""
    ranked = sorted(seconds.items(), key=lambda item: (-item[1], item[0]))[:count]
    return [f"  {value:7.1f} s  {test}" for test, value in ranked if value > 0]


def over_budget(seconds: dict[str, float], baseline: dict[str, float], budget: float) -> list[str]:
    """One message per test that compiled more than `budget` seconds longer than in the baseline. A test
    missing from the baseline counts from 0 s. Exactly `budget` seconds more is allowed."""
    found = []
    for test in sorted(seconds):
        added = seconds[test] - baseline.get(test, 0.0)
        if added > budget:
            found.append(
                f"{test} added {added:.1f} s of JAX compile time"
                f" ({baseline.get(test, 0.0):.1f} s on master, {seconds[test]:.1f} s here); the limit is {budget:g} s"
            )
    return found


def baseline_path(cache_dir: str, stage: str) -> Path:
    return Path(cache_dir) / "compile-times" / f"{stage}.json"


def load_baseline(path: Path) -> dict[str, float]:
    """The saved seconds, or an empty dict when the file is missing or unreadable."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): float(v) for k, v in data.items() if isinstance(v, int | float)}


def save_baseline(path: Path, seconds: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: round(v, 3) for k, v in sorted(seconds.items())}, indent=0, sort_keys=True))
