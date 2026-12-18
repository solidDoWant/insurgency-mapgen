"""The ``headon`` step of an engine check: two opposing puppets walk at each other on one straight lane.

The plugin logs one ``headon_tick`` line for each game tick of the walk, with the time since the walk began
(``t``), both origins (``ax``, ``ay`` for the Security puppet, ``bx``, ``by`` for the Insurgent one) and the
horizontal ``distance`` between them. The origins stand under the hull centres, so the distance is the one
between the hull centres. The stuck rule of the plugin logs a ``stuck`` line each time it starts a recovery.
The step ends with a ``measure step`` line named ``headon``; a failed one (for example ``no_collision``, when
a puppet does not collide with players) gives no result.

``read_headon`` turns the lines into a ``HeadonResult``: the smallest distance, the seconds spent within
``CLOSE_HULL_WIDTHS`` hull widths of each other, the stuck recoveries of both puppets and an ``outcome``:

- ``stuck``: the puppets never passed each other. They passed when the Insurgent puppet was no longer ahead
  of the Security puppet along the lane (the walk's first direction).
- ``slid_past``: they passed with no stuck recovery, so the bodies pushed or slid past each other.
- ``stepped_aside``: they passed after at least one stuck recovery.

The reader takes the log's text lines, with or without the game's time stamp, and ignores other lines.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

TICK_LINE = "mapgen_puppet headon_tick "
STUCK_LINE = "mapgen_puppet stuck "
STEP_LINE = "mapgen_puppet measure step "
# The width of a player's hull in units (the Source player hull is 32 wide).
HULL_WIDTH = 32.0
CLOSE_HULL_WIDTHS = 2
OUTCOMES = ("stuck", "slid_past", "stepped_aside")
MAX_COORD = 32768.0
# 15 game seconds at any tick rate the server runs.
MAX_TICKS = 100000


class HeadonError(ValueError):
    """The lines give no result: a failed step, a line that is not valid, or no tick line."""


@dataclass(frozen=True)
class HeadonResult:
    min_distance: float
    seconds_close: float
    stuck_recoveries: int
    outcome: str
    ticks: int

    def as_dict(self) -> dict[str, object]:
        return {
            "min_distance": self.min_distance,
            "seconds_close": self.seconds_close,
            "stuck_recoveries": self.stuck_recoveries,
            "outcome": self.outcome,
            "ticks": self.ticks,
        }


def _fields(line: str, marker: str) -> dict[str, str] | None:
    start = line.find(marker)
    if start < 0:
        return None
    fields = {}
    for word in line[start + len(marker) :].split():
        key, separator, value = word.partition("=")
        if separator:
            fields[key] = value
    return fields


def _number(fields: dict[str, str], key: str) -> float:
    try:
        value = float(fields[key])
    except (KeyError, ValueError) as exc:
        raise HeadonError(f"{key} is missing or not a number in a headon line") from exc
    if not math.isfinite(value) or abs(value) > MAX_COORD:
        raise HeadonError(f"{key} is out of range: {value}")
    return value


def read_headon(lines: Iterable[str]) -> HeadonResult:
    """The result of the head-on step in ``lines``; ``HeadonError`` when there is none."""
    ticks: list[tuple[float, float, float, float, float, float]] = []
    uids: set[str] = set()
    stuck: list[str] = []
    for line in lines:
        if (fields := _fields(line, TICK_LINE)) is not None:
            ticks.append(tuple(_number(fields, key) for key in ("t", "ax", "ay", "bx", "by", "distance")))  # type: ignore[arg-type]
            uids.update((fields.get("uid", ""), fields.get("other", "")))
            if len(ticks) > MAX_TICKS:
                raise HeadonError("too many headon_tick lines")
        elif (fields := _fields(line, STUCK_LINE)) is not None:
            stuck.append(fields.get("uid", ""))
        elif (
            (fields := _fields(line, STEP_LINE)) is not None
            and fields.get("name") == "headon"
            and fields.get("status") == "failed"
        ):
            raise HeadonError(f"the headon step failed: {fields.get('reason', 'none')}")
    if not ticks:
        raise HeadonError("no headon_tick line")
    ticks.sort()
    recoveries = sum(1 for uid in stuck if uid in uids)
    return HeadonResult(
        min_distance=min(tick[5] for tick in ticks),
        seconds_close=_seconds_close(ticks),
        stuck_recoveries=recoveries,
        outcome=_outcome(ticks, recoveries),
        ticks=len(ticks),
    )


def _seconds_close(ticks: list[tuple[float, float, float, float, float, float]]) -> float:
    """The time of the intervals between two ticks that start within the close distance."""
    close = CLOSE_HULL_WIDTHS * HULL_WIDTH
    total = sum(after[0] - before[0] for before, after in itertools.pairwise(ticks) if before[5] <= close)
    return round(total, 6)


def _outcome(ticks: list[tuple[float, float, float, float, float, float]], recoveries: int) -> str:
    _, ax, ay, bx, by, _ = ticks[0]
    lane = (bx - ax, by - ay)
    passed = any((tick[3] - tick[1]) * lane[0] + (tick[4] - tick[2]) * lane[1] < 0 for tick in ticks)
    if not passed:
        return "stuck"
    return "stepped_aside" if recoveries else "slid_past"
