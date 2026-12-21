"""The ``mapgen_puppet stance_ticks`` lines of an engine measurement run: how long a stance change takes.

For each weapon, the plugin's stance tries (``docs/dev/puppet-protocol.md``, "Measurement lines") stand
the puppet still, press crouch and hold it until the eye height (the eye above the origin) stops changing,
then let go of crouch and wait the same way. Other tries press prone from standing and from crouched, and
tap it to get up. Each change logs one line: the weapon, the stance it starts
from and the one it goes to (``CHANGES``), ``ticks`` (the game ticks from the press or the release to the
last tick in which the eye height changed), the eye height at the start and at the end, and ``settled``
(0 when the eye was still changing when the plugin stopped waiting). Before it, each command of the change
logs a ``stance_eye`` line: the weapon, the change, ``tick`` (the game ticks since the press or the release),
``z`` (the eye height) and ``input`` (the input that started the change, ``INPUTS``). A get-up is timed from
the tap the game took. When a change has such lines, the reader takes ``ticks`` from them: the last tick
whose eye height differs from the one before it (before the first line, ``z_start``). So a start delay, as
getting up from prone has, counts, and the plugin's own count is not used. The line is not a ``measure`` line,
so an older reader skips it.

``rows`` gives one row for each weapon and change, sorted by weapon, ``from`` and ``to``: ``tries``,
``settled`` (the tries that settled), and over those tries the median, lowest and highest ``ticks`` and the
median ``z_start`` and ``z_end`` (null without a settled try). The rows are sorted, so the same lines give
the same bytes.

The reader works on already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

# The stance changes a try times: from standing to crouched (crouch pressed) and back (crouch released),
# and into prone from standing and from crouched and back to standing (prone is a toggle, so each is one press).
CHANGES = (
    ("crouch", "prone"),
    ("crouch", "stand"),
    ("prone", "stand"),
    ("stand", "crouch"),
    ("stand", "prone"),
)
# The most ticks a change may give: the plugin waits at most 3 game seconds, far fewer ticks.
MAX_TICKS = 100_000
# The largest eye height a line may give, in units; a standing player's eye is 64 units up.
MAX_HEIGHT = 256.0
# The most eye lines one change may have: the plugin waits at most 3 game seconds, far fewer ticks.
MAX_EYE_LINES = 4096
EYE_FIELDS = frozenset({"map", "uid", "weapon", "from", "to", "tick", "z"})
# The input that started the change. A line from an older plugin has no ``input`` field.
INPUTS = ("duck", "jump", "prone", "release")
FIELDS = frozenset({"map", "uid", "weapon", "from", "to", "ticks", "z_start", "z_end", "settled"})


class StanceError(ValueError):
    """A stance_ticks line that is not valid."""


def _int(fields: Mapping[str, str], key: str, low: int, high: int) -> int:
    text = fields[key]
    if not text.lstrip("-").isdigit() or not low <= int(text) <= high:
        raise StanceError(f"{key} must be a whole number from {low} to {high}: {text!r}")
    return int(text)


def _height(fields: Mapping[str, str], key: str) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise StanceError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or abs(value) > MAX_HEIGHT:
        raise StanceError(f"{key} is out of range: {fields[key]!r}")
    return value


def last_change_tick(z_start: float, series: list[tuple[int, float]]) -> int:
    """The ticks from the press to the last logged tick whose eye height differs from the tick before it
    (0 when the eye never moved)."""
    last = 0
    before = z_start
    for tick, height in series:
        if height != before:
            last = tick
        before = height
    return last


@dataclass(frozen=True)
class _Change:
    ticks: int
    z_start: float
    z_end: float
    settled: bool


def _whole(value: float) -> float | int:
    return int(value) if value == int(value) else value


@dataclass
class StanceTicks:
    """The stance_ticks lines read so far, by weapon and change."""

    changes: dict[tuple[str, str, str], list[_Change]] = field(default_factory=dict)
    # The eye heights of the change running now, by user id, weapon and change: (tick, z) in log order.
    eyes: dict[tuple[str, str, str, str], list[tuple[int, float]]] = field(default_factory=dict)

    def add_eye(self, fields: Mapping[str, str]) -> None:
        if set(fields) - {"input"} != EYE_FIELDS:
            raise StanceError(f"a stance_eye line needs the fields {sorted(EYE_FIELDS)}, got {sorted(fields)}")
        if "input" in fields and fields["input"] not in INPUTS:
            raise StanceError(f"input must be one of {list(INPUTS)}: {fields['input']!r}")
        change = (fields["from"], fields["to"])
        if change not in CHANGES:
            raise StanceError(f"a stance change must be one of {list(CHANGES)}: {change!r}")
        tick = _int(fields, "tick", 0, MAX_TICKS)
        height = _height(fields, "z")
        series = self.eyes.setdefault((fields["uid"], fields["weapon"], *change), [])
        if series and tick <= series[-1][0]:
            series.clear()  # a new press of the same change
        if len(series) >= MAX_EYE_LINES:
            raise StanceError(f"a change has more than {MAX_EYE_LINES} stance_eye lines")
        series.append((tick, height))

    def add(self, fields: Mapping[str, str]) -> None:
        if set(fields) != FIELDS:
            raise StanceError(f"a stance_ticks line needs the fields {sorted(FIELDS)}, got {sorted(fields)}")
        change = (fields["from"], fields["to"])
        if change not in CHANGES:
            raise StanceError(f"a stance change must be one of {list(CHANGES)}: {change!r}")
        z_start = _height(fields, "z_start")
        ticks = _int(fields, "ticks", 0, MAX_TICKS)
        series = self.eyes.pop((fields["uid"], fields["weapon"], *change), None)
        if series:
            ticks = last_change_tick(z_start, series)
        self.changes.setdefault((fields["weapon"], *change), []).append(
            _Change(
                ticks=ticks,
                z_start=z_start,
                z_end=_height(fields, "z_end"),
                settled=_int(fields, "settled", 0, 1) == 1,
            )
        )

    def rows(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for (weapon, start, end), changes in sorted(self.changes.items()):
            settled = [c for c in changes if c.settled]
            ticks = [c.ticks for c in settled]
            row: dict[str, object] = {"weapon": weapon, "from": start, "to": end, "tries": len(changes)}
            row["settled"] = len(settled)
            row["ticks"] = _whole(statistics.median(ticks)) if ticks else None
            row["ticks_min"] = min(ticks, default=None)
            row["ticks_max"] = max(ticks, default=None)
            row["z_start"] = statistics.median(c.z_start for c in settled) if settled else None
            row["z_end"] = statistics.median(c.z_end for c in settled) if settled else None
            out.append(row)
        return out
