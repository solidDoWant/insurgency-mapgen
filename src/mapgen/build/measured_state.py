"""The state of the puppet at each measured shot, from the plugin's log.

A result says something about a condition (a fitted part, a stance) only if the condition was on when it was measured.
So the plugin logs, in the tick in which it counts a round of a wall try, what the round depends on
(``docs/dev/puppet-protocol.md``, "Measured state line"):

``mapgen_puppet measure_state try=T tick=K rounds=N weapon=W entity=E held=H stance=S flags=F slots=A,B,...``

``entity`` is the gun that the try measures and ``held`` the one in the hands. ``slots`` holds the upgrade in each slot
of the gun, 255 for none, or ``-`` for an entity without slots.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

EMPTY_SLOT = 255
MAX_LINE = 1024
_ANY = re.compile(r"mapgen_puppet measure_state ")
_LINE = re.compile(
    r"mapgen_puppet measure_state try=(?P<number>\d{1,6}) tick=\d{1,10} rounds=(?P<rounds>\d{1,5})"
    r" weapon=(?P<weapon>\w{1,64}) entity=(?P<entity>\d{1,6}) held=(?P<held>-?\d{1,6}) stance=(?P<stance>-?\d{1,3})"
    r" flags=-?\d{1,11} slots=(?P<slots>-|\d{1,5}(?:,\d{1,5}){0,31})\s*$",
    re.ASCII,
)


class MeasuredStateError(ValueError):
    """A state line that cannot be read, or a try whose state changed between its rounds."""


class MeasuredState(NamedTuple):
    """What stays the same for all rounds of a try."""

    stance: int
    upgrades: tuple[tuple[int, int], ...]  # (slot, upgrade) of the filled slots

    def document(self) -> dict[str, object]:
        return {"stance": self.stance, "upgrades": {str(slot): upgrade for slot, upgrade in self.upgrades}}


def read_states(lines: Iterable[str]) -> dict[tuple[str, int], MeasuredState]:
    """The state of each try by weapon and number. A try that plays again (its rounds start over) counts from its last
    start. A gun that is not in the hands, or a state that changes between two rounds, is an error."""
    states: dict[tuple[str, int], MeasuredState] = {}
    last: dict[tuple[str, int], tuple[int, int]] = {}  # the rounds and the entity of the line before
    for line_number, line in enumerate(lines, start=1):
        if _ANY.search(line) is None:
            continue
        match = _LINE.search(line[:MAX_LINE])
        if match is None:
            raise MeasuredStateError(f"line {line_number}: malformed measure_state line")
        key = match["weapon"], int(match["number"])
        rounds, entity = int(match["rounds"]), int(match["entity"])
        if int(match["held"]) != entity:
            raise MeasuredStateError(
                f"line {line_number}: try {key[1]} of {key[0]} fired with another gun in the hands"
            )
        slots = [] if match["slots"] == "-" else [int(slot) for slot in match["slots"].split(",")]
        state = MeasuredState(
            int(match["stance"]), tuple((slot, upgrade) for slot, upgrade in enumerate(slots) if upgrade != EMPTY_SLOT)
        )
        before = last.get(key)
        if before is not None and rounds > before[0] and (states[key], before[1]) != (state, entity):
            raise MeasuredStateError(
                f"line {line_number}: the state of try {key[1]} of {key[0]} changed between its rounds"
            )
        states[key], last[key] = state, (rounds, entity)
    return states
