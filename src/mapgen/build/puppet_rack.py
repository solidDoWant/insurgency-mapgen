"""Weapon racks of the puppets, read from the game log.

After a spawn and after a resupply a puppet draws each of its weapons in turn and waits until the
weapon can fire, because the first draw of a given or resupplied weapon racks it (see "Racking" in
``docs/design/game-mechanics.md``). The ``mapgen_puppet`` plugin logs one line for each weapon it racks::

    mapgen_puppet rack uid=U weapon=W t=S

``U`` is the puppet's user id, ``W`` the weapon's class name and ``S`` the round time in game
seconds when the weapon could fire. A line with a field out of its bounds, or a time that is not a
plain number of 0 or more, is not counted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_STAMP = r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: "
_RACK = re.compile(
    _STAMP + r"mapgen_puppet rack uid=(?P<uid>\d{1,10}) weapon=(?P<weapon>[A-Za-z0-9_]{1,64}) "
    r"t=(?P<t>\d{1,9}(?:\.\d{1,6})?)\s*$"
)


@dataclass(frozen=True)
class Rack:
    """One weapon a puppet racked: its user id, the weapon's class name and the round time."""

    uid: int
    weapon: str
    t: float


def read_racks(lines: Iterable[str]) -> list[Rack]:
    """The rack lines among the log lines, in log order."""
    racks: list[Rack] = []
    for line in lines:
        if (m := _RACK.match(line)) is None:
            continue
        racks.append(Rack(uid=int(m["uid"]), weapon=m["weapon"], t=float(m["t"])))
    return racks


def count_puppet_racks(lines: Iterable[str]) -> int:
    """How many weapons the puppets racked in the log lines."""
    return len(read_racks(lines))
