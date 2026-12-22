"""The ``bounce`` lines of an engine measurement run: where a thrown grenade goes after it touches a pad or a wall.

For each try the plugin logs one line per tick (``tick``, from 0) with the origin of the thrown ``item``. ``surface``
is the station of the try: ``concrete``, ``dirt``, ``wood`` or ``metal`` (a floor pad of that material), ``wall``, or
``moving``: a throw along x onto the concrete pad while the thrower moves along y.
``settled`` is 1 on the last line of a try whose grenade came to rest. Each ``try`` runs the same throw again, and
``try`` numbers them from 0.

A try is reduced to numbers that a person can check against the log:

- ``first_contact``: the first tick whose step to the next origin differs from the step before. The grenade is
  slowed sideways by more than 1 unit per tick, or turned upward by more than 1 unit per tick. In free flight the
  speed changes by less.
- ``x_travel``: the distance along x from the first logged origin to the last.
- ``side_travel``: the distance along y from the first logged origin to the first contact, or to the last origin
  when the grenade touches nothing. A thrower that stands still gives about 0, and ``moving`` gives the thrower's
  speed for the time of the flight.
- ``rebound``: for a floor pad, the height between the lowest and the highest origin after the first contact.
- ``wall_speed_kept``: for the wall, the sideways speed on the tick after the first contact, over the sideways speed
  just before it. A grenade that is thrown back gives a negative number.

``rows`` gives one row for each item and surface, from the lowest try number: the numbers above, the ``ticks`` logged
and whether the grenade ``settled``. Tries repeat each other, so the lowest try stands for the case; ``tries`` counts
them, and ``spread`` is the largest difference of ``x_travel`` between tries. Rows are sorted, so the same lines give
the same bytes. The reader works on already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise

KIND = "bounce"
SURFACES = ("concrete", "dirt", "wood", "metal", "wall", "moving")
FIELDS = frozenset({"map", "uid", "item", "surface", "try", "tick", "x", "y", "z", "settled"})
MAX_COORD = 32768.0
MAX_TRY = 1000
# A watch of 10 seconds is at most a few thousand ticks at any tick rate the server runs.
MAX_TICK = 10000
# The change of speed per tick that marks a touch: free flight changes it by far less.
TOUCH_STEP = 1.0


class BounceError(ValueError):
    """A bounce line that is not valid."""


def _number(fields: Mapping[str, str], key: str) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise BounceError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not -MAX_COORD <= value <= MAX_COORD:
        raise BounceError(f"{key} must be from {-MAX_COORD} to {MAX_COORD}: {fields[key]!r}")
    return value


def _count(fields: Mapping[str, str], key: str, high: int) -> int:
    value = fields[key]
    if not value.isdigit() or int(value) > high:
        raise BounceError(f"{key} must be a whole number from 0 to {high}: {value!r}")
    return int(value)


@dataclass
class _Track:
    origins: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    settled: bool = False


def _path(track: _Track) -> list[tuple[float, float, float]]:
    ticks = sorted(track.origins)
    if ticks != list(range(len(ticks))):
        raise BounceError("a try has a gap in its ticks")
    return [track.origins[tick] for tick in ticks]


def _first_contact(path: list[tuple[float, float, float]]) -> int | None:
    """The first tick whose step to the next origin differs from the step before by more than
    ``TOUCH_STEP`` sideways or upward."""
    steps = [(b[0] - a[0], b[2] - a[2]) for a, b in pairwise(path)]
    for i in range(1, len(steps)):
        slowed = abs(steps[i][0] - steps[i - 1][0]) > TOUCH_STEP
        turned = steps[i][1] - steps[i - 1][1] > TOUCH_STEP
        if slowed or turned:
            return i
    return None


def _travel(track: _Track) -> float:
    path = _path(track)
    return round(path[-1][0] - path[0][0], 2)


def _summary(track: _Track, surface: str) -> dict[str, object]:
    path = _path(track)
    contact = _first_contact(path)
    row: dict[str, object] = {
        "first_contact": contact,
        "x_travel": _travel(track),
        "side_travel": round(path[-1 if contact is None else contact][1] - path[0][1], 2),
        "ticks": len(path) - 1,
        "settled": "yes" if track.settled else "no",
        "rebound": None,
        "wall_speed_kept": None,
    }
    if contact is None:
        return row
    if surface == "wall":
        before = path[contact][0] - path[contact - 1][0]
        if before > 0 and contact + 1 < len(path):
            row["wall_speed_kept"] = round((path[contact + 1][0] - path[contact][0]) / before, 3)
    else:
        after = [p[2] for p in path[contact:]]
        row["rebound"] = round(max(after) - min(after), 2)
    return row


@dataclass
class Bounce:
    """The bounce lines read so far, by item, surface and try."""

    tracks: dict[tuple[str, str, int], _Track] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        item = fields["item"]
        if not item:
            raise BounceError("item is empty")
        surface = fields["surface"]
        if surface not in SURFACES:
            raise BounceError(f"surface must be one of {list(SURFACES)}: {surface!r}")
        attempt = _count(fields, "try", MAX_TRY)
        tick = _count(fields, "tick", MAX_TICK)
        origin = (_number(fields, "x"), _number(fields, "y"), _number(fields, "z"))
        if fields["settled"] not in ("0", "1"):
            raise BounceError(f"settled must be 0 or 1: {fields['settled']!r}")
        track = self.tracks.setdefault((item, surface, attempt), _Track())
        if track.settled:
            raise BounceError(f"a line after the grenade settled: {item} {surface} try {attempt}")
        if tick in track.origins:
            raise BounceError(f"tick {tick} twice: {item} {surface} try {attempt}")
        track.origins[tick] = origin
        track.settled = fields["settled"] == "1"

    def rows(self) -> list[dict[str, object]]:
        cases: dict[tuple[str, str], list[tuple[int, _Track]]] = {}
        for (item, surface, attempt), track in sorted(self.tracks.items()):
            cases.setdefault((item, surface), []).append((attempt, track))
        rows: list[dict[str, object]] = []
        for (item, surface), tries in sorted(cases.items()):
            first = _summary(tries[0][1], surface)
            travels = [_travel(track) for _, track in tries]
            rows.append(
                {"item": item, "surface": surface, "tries": len(tries), **first}
                | {"spread": round(max(travels) - min(travels), 2)}
            )
        return rows

    def sections(self) -> dict[str, list[dict[str, object]]]:
        """The ``grenade_bounce`` section, or none when no line was read."""
        return {"grenade_bounce": self.rows()} if self.tracks else {}
