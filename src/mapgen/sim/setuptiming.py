"""Where a training start spends its setup time: one record per part (reading a map, building its hull links,
sampling its regions) and map, kept in memory until the trainer writes them to `timing.jsonl`, or written there as
soon as they are made while `written_to` is in effect, so a setup that is stopped still shows the parts it finished.
The trainer also writes a stage's first-exam timing (`"phase": "first_exam"`) through it."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mapgen.memory import process_memory_bytes

_PARTS: list[dict[str, Any]] = []
# The file and the fields each record is written with, while `written_to` is in effect.
_SINKS: list[tuple[Path, dict[str, Any]]] = []
# Told the name of each part as it ends, while the trainer shows the setup's progress.
listeners: list[Callable[[str], None]] = []


def record(part: str, seconds: float, map_name: str | None = None, **extra: Any) -> None:
    """Note that `part` took `seconds` (for `map_name`, when it is about one map)."""
    for listener in listeners:
        listener(part)
    line: dict[str, Any] = {"part": part, "seconds": round(seconds, 3), **extra}
    if map_name is not None:
        line["map"] = map_name
    if not _SINKS:
        _PARTS.append(line)
        return
    path, fields = _SINKS[-1]
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps({**fields, **line, "time": round(time.time(), 3)}, sort_keys=True) + "\n")


@contextmanager
def written_to(path: Path, **fields: Any) -> Generator[None]:
    """Append each record made in the block to `path` at once, as a JSON line with `fields` added."""
    _SINKS.append((path, fields))
    try:
        yield
    finally:
        _SINKS.pop()


def writing() -> bool:
    """Whether records are written at once (`written_to` is in effect)."""
    return bool(_SINKS)


@contextmanager
def timed(part: str, map_name: str | None = None) -> Generator[None]:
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


class Marks:
    """Time and resident memory at named points of one piece of work: each mark records the seconds since the
    previous mark (or since the start) as part `<prefix>_<name>`, with the process's memory at that point."""

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._last = time.monotonic()

    def __call__(self, name: str, **extra: Any) -> None:
        now = time.monotonic()
        memory: dict[str, Any] = dict(process_memory_bytes())
        record(f"{self._prefix}_{name}", now - self._last, **memory, **extra)
        self._last = time.monotonic()
