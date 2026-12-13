"""The ``pickup_aim`` lines of an engine measurement run: how far off the item a use press still picks it up.

A ``pickup_aim`` line is one try in which the puppet stood ``distance`` units (horizontal) short of a dropped
``weapon``, turned its view off the item by ``yaw`` and ``pitch`` degrees (pitch up positive) and held use.
The ``try`` names what the view did (``TRIES``): ``aim``, a planned yaw or pitch offset; ``edge``, the yaw at
which a line from the eye last hits the item's collision; ``past``, 1 unit past that edge at the item, which
tells a line trace from a hull; ``wall``, the view at the item through a thin wall; ``second``, the view at
the item with a second item of the same class on the lane between it and the puppet. ``picked`` is the item
the puppet got: ``item`` (the item it aimed at), ``second`` (only on a ``second`` try) or ``none``.
``blocked`` is 1 when a line from the eye to the item hit the wall of a ``wall`` try, 0 when it did not, and
-1 on every other try.

``rows`` gives one row for each weapon, try, distance, yaw and pitch (an ``edge`` and a ``past`` try find
their yaw at the item, so their rows group by distance and give the median ``yaw``), with the tries,
``picked`` (``yes``, ``no`` or ``mixed``: the puppet got an item), the count of each ``picked`` value and
``blocked`` (``yes``, ``no`` or ``mixed`` on a ``wall`` row, null otherwise). The rows are sorted, so the
same lines give the same bytes. The reader works on already parsed ``key=value`` fields;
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
# The tries whose yaw the plugin finds at the item.
FOUND_YAW = ("edge", "past")
FIELDS = frozenset({"map", "uid", "weapon", "try", "distance", "yaw", "pitch", "blocked", "picked"})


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


@dataclass
class PickupAim:
    """The pickup_aim lines read so far, by weapon, try, distance, yaw and pitch."""

    tries: dict[tuple[str, str, float, float, float], list[tuple[str, int, float]]] = field(default_factory=dict)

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
        pitch = _number(fields, "pitch", -MAX_OFFSET, MAX_OFFSET)
        key = (weapon, kind, distance, 0.0 if kind in FOUND_YAW else yaw, pitch)
        self.tries.setdefault(key, []).append((picked, blocked, yaw))

    def rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for (weapon, kind, distance, yaw, pitch), tries in sorted(self.tries.items()):
            picks = [picked for picked, _, _ in tries]
            rows.append(
                {
                    "weapon": weapon,
                    "try": kind,
                    "distance": distance,
                    "yaw": statistics.median(y for _, _, y in tries) if kind in FOUND_YAW else yaw,
                    "pitch": pitch,
                    "tries": len(tries),
                    "picked": _yes_no([p != "none" for p in picks]),
                    "item": picks.count("item"),
                    "second": picks.count("second"),
                    "none": picks.count("none"),
                    "blocked": _yes_no([b == 1 for _, b, _ in tries]) if kind == "wall" else None,
                }
            )
        return rows
