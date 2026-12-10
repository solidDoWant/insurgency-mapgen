"""Where a training start spends its setup time: one record per part (reading a map, building its hull links,
sampling its regions) and map, kept in memory until the trainer writes them to `timing.jsonl`."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_PARTS: list[dict[str, Any]] = []


def record(part: str, seconds: float, map_name: str | None = None, **extra: Any) -> None:
    """Note that `part` took `seconds` (for `map_name`, when it is about one map)."""
    line: dict[str, Any] = {"part": part, "seconds": round(seconds, 3), **extra}
    if map_name is not None:
        line["map"] = map_name
    _PARTS.append(line)


@contextmanager
def timed(part: str, map_name: str | None = None) -> Iterator[None]:
    """Record the time of the block as `part`."""
    began = time.monotonic()
    try:
        yield
    finally:
        record(part, time.monotonic() - began, map_name)


def drain() -> list[dict[str, Any]]:
    """The records since the last call, in the order they were made."""
    out = list(_PARTS)
    _PARTS.clear()
    return out
