"""When a thrown item leaves the hand and when its fuse starts, from each item's own times.

A pin pull plays in its length divided by the thrower's rate (`mapgen.sim.guns.BOT_PRIME_RATE` for the bot team), in
whole engine ticks. The throw starts when the pull is over and the button is up, and the item leaves the hand a delay of
the throw's animation later, which no rate shortens. So a release comes ``max(pull / rate, hold) + delay`` after the
press.

The pulls are the lengths of the item's view model (``weapon_timings.json`` ``throw``). The delay is what is left of the
measured release of a player after the pull (``item_measurements.json`` ``throw``, which also names the pull that each
way to throw plays and the measured start of the fuse). The bot team's fuse starts as much sooner as the event of the
model that starts it comes sooner in the faster pull. A value that an item does not have comes from the usual item of
its kind, so a new item with rows of its own needs no code.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any, Final, NamedTuple

from mapgen.sim import weapon_timings
from mapgen.sim.thrown import usual_items

MEASUREMENTS_FILE: Final = Path(__file__).with_name("item_measurements.json")


class ThrowTimes(NamedTuple):
    """An item's times in engine ticks (`weapon_timings.TICK`); pairs are overhand and underhand."""

    pull: tuple[int, int]
    delay: tuple[int, int]
    fuse: int  # a player's press to the start of the fuse of an overhand throw
    pin: int  # the event of the overhand pull that starts the fuse

    def release(self, underhand: int, rate: float = 1.0, hold: float = 0.0) -> float:
        """Seconds from the press to the release for a thrower who pulls `rate` times as fast as a player and holds the
        button `hold` seconds."""
        pull = math.ceil(self.pull[underhand] / rate)
        return (max(pull, _up(hold)) + self.delay[underhand]) * weapon_timings.TICK

    def fuse_start(self, rate: float = 1.0) -> float:
        """Seconds from the press to the start of the fuse of an overhand throw, for a thrower of `rate`."""
        return max(self.fuse - (self.pin - math.ceil(self.pin / rate)), 1) * weapon_timings.TICK


class ChargeTimes(NamedTuple):
    """Seconds that the trigger of a charge takes."""

    ready: float  # from the release of the charge until the trigger takes a press
    away: float  # to put the trigger away
    back: float  # to put it away and draw the next charge


def charge_times(item: str | None) -> ChargeTimes:
    """The times of the charge `item`; without a row, those of the usual one."""
    rows = json.loads(MEASUREMENTS_FILE.read_text(encoding="utf-8"))["charge"]
    row = rows.get(item) or rows[usual_items()["c4"]]
    return ChargeTimes(row["ready"], row["away"], row["back"])


def _up(seconds: float) -> int:
    """The engine ticks that `seconds` of an animation or a held button take: a started tick counts."""
    return math.ceil(seconds / weapon_timings.TICK - 1e-6)


@cache
def measurements() -> Mapping[str, Mapping[str, Any]]:
    """The measured rows by item (`MEASUREMENTS_FILE`)."""
    rows: Mapping[str, Mapping[str, Any]] = json.loads(MEASUREMENTS_FILE.read_text(encoding="utf-8"))["throw"]
    return rows


def of(item: str | None, kind: str) -> ThrowTimes | None:
    """The times of the thrown item `item` of the simulator's `kind` (None: the kind's usual item); None where neither
    has a measured release and pulls, as for a charge."""
    names = [n for n in (item, usual_items().get(kind)) if n]

    def first(rows: Mapping[str, Mapping[str, Any]], key: str) -> Any:
        found = (rows[n][key] for n in names if n in rows and rows[n].get(key) is not None)
        return next(found, None)

    rows, animations = measurements(), weapon_timings.load_throws()
    release, pulls = first(rows, "release"), first(rows, "pulls")
    if release is None or pulls is None:
        return None
    lengths = [first(animations, name) for name in pulls]
    pin = first(animations, "pin")
    if None in lengths or pin is None:
        return None
    pull = (_up(lengths[0]), _up(lengths[1]))
    fuse = first(rows, "fuse_start")
    return ThrowTimes(
        pull,
        (round(release[0] / weapon_timings.TICK) - pull[0], round(release[1] / weapon_timings.TICK) - pull[1]),
        _up(pin) if fuse is None else round(fuse / weapon_timings.TICK),
        _up(pin),
    )
