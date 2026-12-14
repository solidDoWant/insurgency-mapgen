"""The ``drop_settle`` lines of an engine measurement run: how far a dropped weapon or a thrown grenade travels.

The puppet drops a weapon or throws a grenade (``item``, its class) while moving at ``speed`` units per second,
on the flat lane or a drop ramp of ``fixture_measure`` (``surface``: ``flat``, or ``<angle>_up`` and
``<angle>_down`` for the 30 and 40 degree ramps). Each case runs several times; ``try`` numbers them from 0.
From the tick the item leaves the puppet, the plugin logs one line per tick (``tick``, from 0) with the
item's origin (``x``, ``y``, ``z``) until the item stops moving or the watch ends. ``settled`` is 1 on the
last line of a try that stopped, and 0 on every other line.

``rows`` gives one row for each item, surface, speed and try: the start and end origin, the horizontal
``distance`` and the ``drop`` in height between them, the ``ticks`` logged and whether the item settled.
``settle`` gives one row for each item, surface and speed: the tries and the median, lowest and highest
distance. Both are sorted, so the same lines give the same bytes. The reader works on already parsed
``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls it for the ``drop_settle`` kind.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

KIND = "drop_settle"
SURFACES = ("flat", "30_up", "30_down", "40_up", "40_down")
FIELDS = frozenset({"map", "uid", "item", "surface", "speed", "try", "tick", "x", "y", "z", "settled"})
MAX_COORD = 32768.0
MAX_SPEED = 1000.0
MAX_TRY = 1000
# A watch of 10 seconds is at most a few thousand ticks at any tick rate the server runs.
MAX_TICK = 10000


class DropSettleError(ValueError):
    """A drop_settle line that is not valid."""


def _number(fields: Mapping[str, str], key: str, low: float, high: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise DropSettleError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise DropSettleError(f"{key} must be from {low} to {high}: {fields[key]!r}")
    return value


def _count(fields: Mapping[str, str], key: str, high: int) -> int:
    value = fields[key]
    if not value.isdigit() or int(value) > high:
        raise DropSettleError(f"{key} must be a whole number from 0 to {high}: {value!r}")
    return int(value)


@dataclass
class _Track:
    """The origins of one try, by tick, and whether its last line said the item settled."""

    origins: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    settled: bool = False


@dataclass
class DropSettle:
    """The drop_settle lines read so far, by item, surface, speed and try."""

    tracks: dict[tuple[str, str, float, int], _Track] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        item = fields["item"]
        if not item:
            raise DropSettleError("item is empty")
        surface = fields["surface"]
        if surface not in SURFACES:
            raise DropSettleError(f"surface must be one of {list(SURFACES)}: {surface!r}")
        speed = _number(fields, "speed", 0.0, MAX_SPEED)
        attempt = _count(fields, "try", MAX_TRY)
        tick = _count(fields, "tick", MAX_TICK)
        origin = (
            _number(fields, "x", -MAX_COORD, MAX_COORD),
            _number(fields, "y", -MAX_COORD, MAX_COORD),
            _number(fields, "z", -MAX_COORD, MAX_COORD),
        )
        if fields["settled"] not in ("0", "1"):
            raise DropSettleError(f"settled must be 0 or 1: {fields['settled']!r}")
        track = self.tracks.setdefault((item, surface, speed, attempt), _Track())
        if track.settled:
            raise DropSettleError(f"a line after the item settled: {item} {surface} {speed} try {attempt}")
        if tick in track.origins:
            raise DropSettleError(f"tick {tick} twice: {item} {surface} {speed} try {attempt}")
        track.origins[tick] = origin
        track.settled = fields["settled"] == "1"

    def rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for (item, surface, speed, attempt), track in sorted(self.tracks.items()):
            start, end = _ends(track)
            rows.append(
                {
                    "item": item,
                    "surface": surface,
                    "speed": speed,
                    "try": attempt,
                    "start": list(start),
                    "end": list(end),
                    "distance": _distance(track),
                    "drop": start[2] - end[2],
                    "ticks": max(track.origins) - min(track.origins),
                    "settled": track.settled,
                }
            )
        return rows

    def sections(self) -> dict[str, list[dict[str, object]]]:
        """The ``drop_settle`` and ``drop_settle_cases`` sections, or none when no line was read."""
        return {"drop_settle": self.rows(), "drop_settle_cases": self.settle()} if self.tracks else {}

    def settle(self) -> list[dict[str, object]]:
        cases: dict[tuple[str, str, float], list[float]] = {}
        for (item, surface, speed, _), track in self.tracks.items():
            cases.setdefault((item, surface, speed), []).append(_distance(track))
        return [
            {
                "item": item,
                "surface": surface,
                "speed": speed,
                "tries": len(distances),
                "distance": statistics.median(distances),
                "lowest": min(distances),
                "highest": max(distances),
            }
            for (item, surface, speed), distances in sorted(cases.items())
        ]


def _ends(track: _Track) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return track.origins[min(track.origins)], track.origins[max(track.origins)]


def _distance(track: _Track) -> float:
    """The horizontal distance from the item's first logged origin to its last."""
    start, end = _ends(track)
    return math.hypot(end[0] - start[0], end[1] - start[1])
