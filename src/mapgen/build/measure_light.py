"""The ``light`` and ``flash`` lines of an engine measurement run: what light does to stock bots and players.

A ``light`` line is one try in which the puppet stands still in one lit area of the fixture map (``AREAS``:
dark, medium, or facing a bright light) in view of a stock bot, for at most ``watch`` game seconds. It
gives the seconds from the moment the puppet stood in view to the bot's first shot at it, or -1 when the
bot did not fire in the watch. Each area has a ``near`` bot station and a ``far`` one (``STATIONS``); the
line's ``station`` names the one the bot stood at, and a line without it is from the near station.
``light_rows`` gives one row for each area and station with the tries, ``shot`` (``yes`` when the bot fired
in every try, ``no`` when in none, ``mixed`` otherwise), ``shot_share`` (the share of tries in which it fired),
the median ``first_shot`` over the tries in which it
fired (null without one), the median ``distance`` and the longest ``watch``.

A ``flash`` line is one flashbang that went off ``distance`` units from the puppet's eye, ``angle`` degrees
off the puppet's view (0 faces the flashbang, 180 faces away), with or without line of sight (``sight``).
It gives the flash the game set on the player: ``m_flFlashDuration`` (seconds; 0 is no flash) and
``m_flFlashMaxAlpha`` (0 to 255). ``flash_rows`` gives one row for each sight (``clear`` or ``blocked``),
distance and angle, with the tries, ``blinded`` (``yes``, ``no`` or ``mixed`` over a duration above 0)
and the median ``duration`` and ``alpha``. These rows give the strength curve of the flash model.

The rows are sorted, so the same lines give the same bytes. The reader works on already parsed
``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls it for these kinds.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

KINDS = ("light", "flash")
# The lit areas of the fixture map, by name.
AREAS = ("bright", "dark", "medium")
# The bot stations of each lit area: one inside the bot's close silhouette range and one beyond it.
STATIONS = ("far", "near")
# The station of a light line that names none: the plugin had only the near station before the far one.
DEFAULT_STATION = "near"
# A flash line's ``sight`` is 1 when the flashbang saw the eye, 0 when a wall blocked it.
SIGHTS = {"1": "clear", "0": "blocked"}
MAX_DISTANCE = 32768.0
MAX_WATCH = 600.0
MAX_ANGLE = 180.0
MAX_ALPHA = 255.0
# A flash lasts seconds; a longer duration is not a flash the game set.
MAX_DURATION = 60.0
FIELDS = {
    "light": frozenset({"map", "uid", "area", "station", "distance", "watch", "seconds"}),
    "flash": frozenset({"map", "uid", "distance", "angle", "sight", "duration", "alpha"}),
}


class LightError(ValueError):
    """A light or flash line that is not valid."""


def _number(fields: Mapping[str, str], key: str, low: float, high: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise LightError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise LightError(f"{key} must be from {low} to {high}: {fields[key]!r}")
    return value


def _positive(fields: Mapping[str, str], key: str, high: float) -> float:
    value = _number(fields, key, 0.0, high)
    if value <= 0.0:
        raise LightError(f"{key} must be above 0: {fields[key]!r}")
    return value


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _yes_no(flags: list[bool]) -> str:
    return "yes" if all(flags) else "no" if not any(flags) else "mixed"


@dataclass(frozen=True)
class _LightTry:
    distance: float
    watch: float
    # None when the bot did not fire in the watch.
    seconds: float | None


@dataclass(frozen=True)
class _FlashTry:
    duration: float
    alpha: float


@dataclass
class Light:
    """The light and flash lines read so far."""

    lit: dict[tuple[str, str], list[_LightTry]] = field(default_factory=dict)
    flashes: dict[tuple[str, float, float], list[_FlashTry]] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind == "light":
            self._add_light(fields)
        else:
            self._add_flash(fields)

    def _add_light(self, fields: Mapping[str, str]) -> None:
        area = fields["area"]
        if area not in AREAS:
            raise LightError(f"area must be one of {list(AREAS)}: {area!r}")
        station = fields["station"]
        if station not in STATIONS:
            raise LightError(f"station must be one of {list(STATIONS)}: {station!r}")
        watch = _positive(fields, "watch", MAX_WATCH)
        seconds = _number(fields, "seconds", -1.0, watch)
        if -1.0 < seconds < 0.0:
            raise LightError(f"seconds must be -1 or from 0 to the watch: {fields['seconds']!r}")
        tried = _LightTry(_positive(fields, "distance", MAX_DISTANCE), watch, None if seconds < 0 else seconds)
        self.lit.setdefault((area, station), []).append(tried)

    def _add_flash(self, fields: Mapping[str, str]) -> None:
        sight = SIGHTS.get(fields["sight"])
        if sight is None:
            raise LightError(f"sight must be one of {sorted(SIGHTS)}: {fields['sight']!r}")
        key = (
            sight,
            _positive(fields, "distance", MAX_DISTANCE),
            _number(fields, "angle", 0.0, MAX_ANGLE),
        )
        tried = _FlashTry(_number(fields, "duration", 0.0, MAX_DURATION), _number(fields, "alpha", 0.0, MAX_ALPHA))
        self.flashes.setdefault(key, []).append(tried)

    def light_rows(self) -> list[dict[str, object]]:
        return [
            {
                "area": area,
                "station": station,
                "tries": len(tries),
                "shot": _yes_no([t.seconds is not None for t in tries]),
                "shot_share": sum(t.seconds is not None for t in tries) / len(tries),
                "first_shot": _median([t.seconds for t in tries if t.seconds is not None]),
                "distance": statistics.median(t.distance for t in tries),
                "watch": max(t.watch for t in tries),
            }
            for (area, station), tries in sorted(self.lit.items())
        ]

    def flash_rows(self) -> list[dict[str, object]]:
        return [
            {
                "sight": sight,
                "distance": distance,
                "angle": angle,
                "tries": len(tries),
                "blinded": _yes_no([t.duration > 0.0 for t in tries]),
                "duration": statistics.median(t.duration for t in tries),
                "alpha": statistics.median(t.alpha for t in tries),
            }
            for (sight, distance, angle), tries in sorted(self.flashes.items())
        ]
