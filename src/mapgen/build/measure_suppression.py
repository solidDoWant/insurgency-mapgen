"""The suppression lines of an engine measurement run: the rise per bullet, its decay, its spread and its sway.

A target puppet stands still while a second puppet fires past its head. The game keeps a suppression level
from 0 to 100 on each player, and the plugin reads the target's level. Four kinds of line:

- ``suppress``: one bullet that passed the target. ``path`` is ``open`` (nothing between the shooter and
  the target) or ``wall`` (the bullet went through a wall before it passed the target). ``distance`` is the
  miss distance in units, from the target's eye to the bullet's path. ``before`` and ``after`` are the
  target's level before the shot and at the first tick after it, so ``after - before`` is the rise of one
  bullet.
- ``suppress_level``: the target's level ``seconds`` after the bullet of the decay try ``try``. The plugin
  logs one line per tick, because one line holds at most 512 characters.
- ``suppress_spread``: one shot of a puppet whose level the plugin holds at ``level``. ``angle`` is the angle
  in degrees between the puppet's aim and the line from its eye to the bullet's impact.
- ``suppress_sway``: one tick of the try ``try`` of a puppet whose level the plugin holds at ``level``,
  ``seconds`` after the try starts. ``pitch`` and ``yaw`` are the offset in degrees of the barrel's direction
  from the view: the sway, which the level scales.

``rows`` gives one row for each weapon, path and distance with the tries and the median ``rise``.
``decay`` gives, over the decay tries, the median ``hold`` (the seconds after the bullet of the last tick at
the highest level, so the time before the level starts to fall) and the median ``rate`` (the fall per second
from that tick to the first tick at the lowest level that follows; a try whose level never falls has no
rate), or null without a line. ``spread_rows`` gives one row for each weapon and level with the shots and the
median and largest ``angle``. ``sway_rows`` gives one row for each weapon and level with the ticks, the
median and largest offset angle (the aim offset and the sway radius, the angle being the length of the
(pitch, yaw) offset) and ``speed``, the median over each try's consecutive ticks of the offset's change in
degrees per second (null without two ticks in a try). The rows are sorted, so the same lines give the same
bytes. The reader works on
already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls it for these kinds.
"""

from __future__ import annotations

import itertools
import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

RISE_KIND = "suppress"
LEVEL_KIND = "suppress_level"
SPREAD_KIND = "suppress_spread"
SWAY_KIND = "suppress_sway"
KINDS = (RISE_KIND, LEVEL_KIND, SPREAD_KIND, SWAY_KIND)
PATHS = ("open", "wall")
MAX_LEVEL = 100.0
MAX_DISTANCE = 32768.0
MAX_SECONDS = 600.0
MAX_ANGLE = 180.0
MAX_TRY = 1e10
FIELDS = {
    RISE_KIND: frozenset({"map", "uid", "weapon", "path", "distance", "before", "after"}),
    LEVEL_KIND: frozenset({"map", "uid", "try", "seconds", "level"}),
    SPREAD_KIND: frozenset({"map", "uid", "weapon", "level", "angle"}),
    SWAY_KIND: frozenset({"map", "uid", "weapon", "level", "try", "seconds", "pitch", "yaw"}),
}


class SuppressionError(ValueError):
    """A suppression line that is not valid."""


def _number(fields: Mapping[str, str], key: str, low: float, high: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise SuppressionError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise SuppressionError(f"{key} must be from {low} to {high}: {fields[key]!r}")
    return value


def _weapon(fields: Mapping[str, str]) -> str:
    if not fields["weapon"]:
        raise SuppressionError("weapon is empty")
    return fields["weapon"]


def decay_of(samples: list[tuple[float, float]]) -> tuple[float, float | None]:
    """The hold seconds and the fall per second (None when the level never falls) of one decay try.

    ``samples`` are the try's (seconds, level) pairs in any order."""
    ordered = sorted(samples)
    peak = max(level for _, level in ordered)
    top = max(i for i, (_, level) in enumerate(ordered) if level == peak)
    hold = ordered[top][0]
    low = min(level for _, level in ordered[top:])
    if low == peak:
        return hold, None
    end = next(i for i in range(top, len(ordered)) if ordered[i][1] == low)
    return hold, (peak - low) / (ordered[end][0] - hold)


@dataclass
class Suppression:
    """The suppression lines read so far."""

    rises: dict[tuple[str, str, float], list[float]] = field(default_factory=dict)
    levels: dict[tuple[float, float], dict[float, float]] = field(default_factory=dict)
    angles: dict[tuple[str, float], list[float]] = field(default_factory=dict)
    sways: dict[tuple[str, float, float, float], dict[float, tuple[float, float]]] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind == RISE_KIND:
            key = (_weapon(fields), fields["path"], _number(fields, "distance", 0.0, MAX_DISTANCE))
            if key[1] not in PATHS:
                raise SuppressionError(f"path must be one of {list(PATHS)}: {fields['path']!r}")
            before = _number(fields, "before", 0.0, MAX_LEVEL)
            after = _number(fields, "after", 0.0, MAX_LEVEL)
            self.rises.setdefault(key, []).append(after - before)
        elif kind == LEVEL_KIND:
            try_key = (_number(fields, "uid", 0.0, MAX_TRY), _number(fields, "try", 0.0, MAX_TRY))
            seconds = _number(fields, "seconds", 0.0, MAX_SECONDS)
            samples = self.levels.setdefault(try_key, {})
            if seconds in samples:
                raise SuppressionError(f"two levels of one try at {seconds} seconds")
            samples[seconds] = _number(fields, "level", 0.0, MAX_LEVEL)
        elif kind == SPREAD_KIND:
            key2 = (_weapon(fields), _number(fields, "level", 0.0, MAX_LEVEL))
            self.angles.setdefault(key2, []).append(_number(fields, "angle", 0.0, MAX_ANGLE))
        elif kind == SWAY_KIND:
            key3 = (
                _weapon(fields),
                _number(fields, "level", 0.0, MAX_LEVEL),
                _number(fields, "uid", 0.0, MAX_TRY),
                _number(fields, "try", 0.0, MAX_TRY),
            )
            seconds = _number(fields, "seconds", 0.0, MAX_SECONDS)
            ticks = self.sways.setdefault(key3, {})
            if seconds in ticks:
                raise SuppressionError(f"two sway ticks of one try at {seconds} seconds")
            ticks[seconds] = (
                _number(fields, "pitch", -MAX_ANGLE, MAX_ANGLE),
                _number(fields, "yaw", -MAX_ANGLE, MAX_ANGLE),
            )
        else:
            raise SuppressionError(f"not a suppression line: {kind!r}")

    def rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "path": path,
                "distance": distance,
                "tries": len(rises),
                "rise": statistics.median(rises),
            }
            for (weapon, path, distance), rises in sorted(self.rises.items())
        ]

    def decay(self) -> dict[str, object] | None:
        if not self.levels:
            return None
        decays = [decay_of(list(samples.items())) for _, samples in sorted(self.levels.items())]
        rates = [rate for _, rate in decays if rate is not None]
        return {
            "tries": len(decays),
            "hold": statistics.median(hold for hold, _ in decays),
            "rate": statistics.median(rates) if rates else None,
        }

    def spread_rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "level": level,
                "shots": len(angles),
                "median": statistics.median(angles),
                "max": max(angles),
            }
            for (weapon, level), angles in sorted(self.angles.items())
        ]

    def sway_rows(self) -> list[dict[str, object]]:
        offsets: dict[tuple[str, float], list[float]] = {}
        speeds: dict[tuple[str, float], list[float]] = {}
        for (weapon, level, _, _), ticks in sorted(self.sways.items()):
            ordered = sorted(ticks.items())
            offsets.setdefault((weapon, level), []).extend(math.hypot(*offset) for _, offset in ordered)
            steps = speeds.setdefault((weapon, level), [])
            for (t0, (p0, y0)), (t1, (p1, y1)) in itertools.pairwise(ordered):
                steps.append(math.hypot(p1 - p0, y1 - y0) / (t1 - t0))
        return [
            {
                "weapon": weapon,
                "level": level,
                "ticks": len(angles),
                "median": statistics.median(angles),
                "max": max(angles),
                "speed": statistics.median(speeds[(weapon, level)]) if speeds[(weapon, level)] else None,
            }
            for (weapon, level), angles in sorted(offsets.items())
        ]
