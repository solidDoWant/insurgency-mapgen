"""The ``pickup_aim`` lines of an engine measurement run: how far off the item a use press still picks it up.

A ``pickup_aim`` line is one try in which the puppet stood ``distance`` units (horizontal) short of a dropped
``weapon``, turned its view off the item by ``yaw`` and ``planned_pitch`` degrees (pitch up positive) and
held use.
``base_pitch`` is the pitch of the line from the eye to the item (up positive, so negative below the eye).
The yaw turns the view about the vertical, so the offsets are not the angle off the item: ``angle`` is,
the angle in degrees between the view the plugin applied and the line from the eye to the item. The
plugin clamps the view pitch to 89 degrees up or down, and ``pitch`` is the offset after that clamp: it
lies between 0 and ``planned_pitch``. The angles are those of the last command before the puppet got an
item.
``second_angle`` is the angle between the view and the line from the eye to the second item of a
``second`` try, and -1 on every other try.
The ``try`` names what the view did (``TRIES``): ``aim``, a planned yaw or pitch offset; ``edge``, the yaw at
which a line from the eye last hits the item's collision; ``past``, 1 unit past that edge at the item, which
tells a line trace from a hull; ``wall``, the view at the item through a thin wall; ``second``, the view at
the item with a second item of the same class held still on the line from the eye to the item, nearer
the eye. ``picked`` is the item
the puppet got: ``item`` (the item it aimed at), ``second`` (only on a ``second`` try) or ``none``.
``blocked`` is 1 when a line from the eye to the item hit the wall of a ``wall`` try, 0 when it did not, and
-1 on every other try.

``rows`` gives one row for each weapon, try, distance, yaw and planned pitch (an ``edge`` and a ``past`` try find
their yaw at the item, so their rows group by distance and give the median ``yaw``), with the median
``base_pitch``, ``applied_pitch`` (the pitch offset after the clamp), ``angle`` and ``second_angle``
(null except on a ``second`` row), the tries (a row's ``pitch`` is the planned pitch),
``picked`` (``yes``, ``no`` or ``mixed``: the puppet got an item), the count of each ``picked`` value and
``blocked`` (``yes``, ``no`` or ``mixed`` on a ``wall`` row, null otherwise). The rows are sorted, so the
same lines give the same bytes. ``cone`` gives, for each weapon and distance, the largest ``angle`` of an
``aim``, ``edge`` or ``past`` try that picked the item up and the smallest of one that picked nothing
(null without such a try): the pickup cone lies between them when the first is below the second. The
reader works on already parsed ``key=value`` fields;
``mapgen.build.measure`` parses the lines and calls it for the ``pickup_aim`` kind.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

KIND = "pickup_aim"
TRIES = ("aim", "edge", "past", "wall", "second")
PICKED = ("item", "second", "none")
MAX_DISTANCE = 32768.0
# A view offset is an angle, at most half a turn either way.
MAX_OFFSET = 180.0
# The view pitch the plugin applies is at most this far up or down; the logged pitches are rounded to
# 0.01 degrees each.
PITCH_LIMIT = 89.0
PITCH_ROUNDING = 0.02
MAX_ANGLE = 180.0
# The tries in which only the view stood between the puppet and the item: the ones the cone summary reads.
VIEW_TRIES = ("aim", "edge", "past")
# The tries whose yaw the plugin finds at the item.
FOUND_YAW = ("edge", "past")
FIELDS = frozenset(
    {
        "map",
        "uid",
        "weapon",
        "try",
        "distance",
        "base_pitch",
        "yaw",
        "planned_pitch",
        "pitch",
        "angle",
        "second_angle",
        "blocked",
        "picked",
    }
)


class PickupAimError(ValueError):
    """A pickup_aim line that is not valid."""


def _number(fields: Mapping[str, str], key: str, low: float, high: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise PickupAimError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise PickupAimError(f"{key} must be from {low} to {high}: {fields[key]!r}")
    return value


def _one_of(fields: Mapping[str, str], key: str, allowed: tuple[str, ...]) -> str:
    if fields[key] not in allowed:
        raise PickupAimError(f"{key} must be one of {list(allowed)}: {fields[key]!r}")
    return fields[key]


def _yes_no(values: list[bool]) -> str:
    return "yes" if all(values) else "no" if not any(values) else "mixed"


@dataclass(frozen=True)
class _Try:
    picked: str
    blocked: int
    yaw: float
    base_pitch: float
    applied_pitch: float
    angle: float
    second_angle: float


@dataclass
class PickupAim:
    """The pickup_aim lines read so far, by weapon, try, distance, yaw and pitch."""

    tries: dict[tuple[str, str, float, float, float], list[_Try]] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        weapon = fields["weapon"]
        if not weapon:
            raise PickupAimError("weapon is empty")
        kind = _one_of(fields, "try", TRIES)
        distance = _number(fields, "distance", 0.0, MAX_DISTANCE)
        if distance <= 0.0:
            raise PickupAimError(f"distance must be above 0: {fields['distance']!r}")
        picked = _one_of(fields, "picked", PICKED)
        if picked == "second" and kind != "second":
            raise PickupAimError(f"a {kind} try has no second item to pick up")
        if fields["blocked"] not in ("-1", "0", "1"):
            raise PickupAimError(f"blocked must be -1, 0 or 1: {fields['blocked']!r}")
        blocked = int(fields["blocked"])
        if (blocked == -1) == (kind == "wall"):
            raise PickupAimError(f"blocked is 0 or 1 exactly on a wall try: {kind} with blocked={blocked}")
        yaw = _number(fields, "yaw", -MAX_OFFSET, MAX_OFFSET)
        planned = _number(fields, "planned_pitch", -MAX_OFFSET, MAX_OFFSET)
        pitch = _number(fields, "pitch", -MAX_OFFSET, MAX_OFFSET)
        if not min(0.0, planned) - PITCH_ROUNDING <= pitch <= max(0.0, planned) + PITCH_ROUNDING:
            raise PickupAimError(f"pitch {pitch} is not between 0 and the planned pitch {planned}")
        base_pitch = _number(fields, "base_pitch", -90.0, 90.0)
        if abs(base_pitch + pitch) > PITCH_LIMIT + PITCH_ROUNDING:
            raise PickupAimError(f"the view pitch {base_pitch + pitch} is past the {PITCH_LIMIT} degree clamp")
        angle = _number(fields, "angle", 0.0, MAX_ANGLE)
        second_angle = _number(fields, "second_angle", -1.0, MAX_ANGLE)
        if (second_angle >= 0.0) != (kind == "second") or -1.0 < second_angle < 0.0:
            raise PickupAimError(
                f"second_angle is an angle exactly on a second try, else -1: {kind} with {second_angle}"
            )
        key = (weapon, kind, distance, 0.0 if kind in FOUND_YAW else yaw, planned)
        self.tries.setdefault(key, []).append(_Try(picked, blocked, yaw, base_pitch, pitch, angle, second_angle))

    def rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for (weapon, kind, distance, yaw, pitch), tries in sorted(self.tries.items()):
            picks = [t.picked for t in tries]
            rows.append(
                {
                    "weapon": weapon,
                    "try": kind,
                    "distance": distance,
                    "yaw": statistics.median(t.yaw for t in tries) if kind in FOUND_YAW else yaw,
                    "pitch": pitch,
                    "base_pitch": statistics.median(t.base_pitch for t in tries),
                    "applied_pitch": statistics.median(t.applied_pitch for t in tries),
                    "angle": statistics.median(t.angle for t in tries),
                    "second_angle": statistics.median(t.second_angle for t in tries) if kind == "second" else None,
                    "tries": len(tries),
                    "picked": _yes_no([p != "none" for p in picks]),
                    "item": picks.count("item"),
                    "second": picks.count("second"),
                    "none": picks.count("none"),
                    "blocked": _yes_no([t.blocked == 1 for t in tries]) if kind == "wall" else None,
                }
            )
        return rows

    def cone(self) -> list[dict[str, object]]:
        by_distance: dict[tuple[str, float], list[_Try]] = {}
        for (weapon, kind, distance, _, _), tries in self.tries.items():
            if kind in VIEW_TRIES:
                by_distance.setdefault((weapon, distance), []).extend(tries)
        rows: list[dict[str, object]] = []
        for (weapon, distance), tries in sorted(by_distance.items()):
            picked = [t.angle for t in tries if t.picked == "item"]
            missed = [t.angle for t in tries if t.picked == "none"]
            rows.append(
                {
                    "weapon": weapon,
                    "distance": distance,
                    "largest_picked": max(picked) if picked else None,
                    "smallest_missed": min(missed) if missed else None,
                }
            )
        return rows
