"""Puppet stuck episodes: a puppet with a move command whose position does not change.

The puppets write no ``stuck`` lines, so ``mapgen.build.stuck`` cannot see one that stands still.
This module reads two kinds of line instead. The plugin's ``mapgen_puppet input`` line (once a
game second, only for living puppets) gives the move command and the round time. The
``mapgen_telemetry pos`` line gives the position (every few game seconds). The position lines are
the source because the input lines carry no position. Only uids that have an input line count, so
bots and players are ignored.

An episode starts at a position line when the puppet's command has been a move for at least
``WINDOW_SECONDS`` and its position is less than ``MOVE_UNITS`` from its position that long ago. It
ends when the puppet is ``MOVE_UNITS`` or more from the episode's start, when it dies, when its
command is no longer a move, when the round time runs backwards (a round restart), or at the end
of the lines. The seconds of an episode run from its start to its end.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

# Same distance as for the bots' stuck episodes.
MOVE_UNITS = 64.0
# Game seconds a puppet must have kept a move command without moving that far.
WINDOW_SECONDS = 10.0

_STAMP = r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: "
_NUMBER = r"-?\d+(?:\.\d+)?"
_INPUT = re.compile(
    _STAMP + r"mapgen_puppet input uid=(?P<uid>\d{1,10}) move=(?P<move>\S+) .*?\bt=(?P<t>" + _NUMBER + r")\s*$"
)
_POS = re.compile(
    _STAMP
    + r"mapgen_telemetry pos uid=(?P<uid>\d{1,10}) .*?\bx=(?P<x>"
    + _NUMBER
    + r") y=(?P<y>"
    + _NUMBER
    + r") z=(?P<z>"
    + _NUMBER
    + r") .*?\bt=(?P<t>"
    + _NUMBER
    + r")"
)
_KILLED = re.compile(_STAMP + r'"[^"<]*<\d{1,10}><[^>]*><[^>]*>" killed "[^"<]*<(?P<uid>\d{1,10})><')

Point = tuple[float, float, float]


@dataclass
class _Puppet:
    last_t: float = 0.0
    # Round time since which the command has been a move; ``None`` while it is not.
    moving_since: float | None = None
    # (time, position) samples since ``moving_since``, oldest first.
    samples: list[tuple[float, Point]] = field(default_factory=list)
    # Start time and position of the open episode.
    episode: tuple[float, Point] | None = None


def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(v) for v in values)


class _Counter:
    def __init__(self) -> None:
        self.puppets: dict[int, _Puppet] = {}
        self.episodes = 0
        self.seconds = 0.0

    def close(self, puppet: _Puppet, at: float) -> None:
        if puppet.episode is not None:
            self.seconds += max(0.0, at - puppet.episode[0])
        puppet.episode = None
        puppet.moving_since = None
        puppet.samples.clear()

    def command(self, uid: int, move: str, t: float) -> None:
        puppet = self.puppets.setdefault(uid, _Puppet())
        if t < puppet.last_t:
            self.close(puppet, puppet.last_t)
        puppet.last_t = t
        if move == "stop":
            self.close(puppet, t)
        elif puppet.moving_since is None:
            puppet.moving_since = t

    def position(self, uid: int, t: float, here: Point) -> None:
        puppet = self.puppets.get(uid)
        if puppet is None:
            return
        if t < puppet.last_t:
            self.close(puppet, puppet.last_t)
        puppet.last_t = t
        if puppet.moving_since is None:
            return
        if puppet.episode is not None:
            if math.dist(puppet.episode[1], here) >= MOVE_UNITS:
                self.close(puppet, t)
                puppet.moving_since = t
                puppet.samples.append((t, here))
            return
        old = [s for s in puppet.samples if s[0] <= t - WINDOW_SECONDS]
        if old and math.dist(old[-1][1], here) < MOVE_UNITS:
            puppet.episode = (t, here)
            self.episodes += 1
        puppet.samples = [*old[-1:], *puppet.samples[len(old) :], (t, here)]

    def death(self, uid: int) -> None:
        puppet = self.puppets.get(uid)
        if puppet is not None:
            self.close(puppet, puppet.last_t)


def count_puppet_stuck(lines: Iterable[str]) -> tuple[int, float]:
    """The puppet stuck episodes in the log lines, and their seconds in total (2 decimals)."""
    counter = _Counter()
    for line in lines:
        if (m := _INPUT.match(line)) is not None:
            t = float(m["t"])
            if math.isfinite(t):
                counter.command(int(m["uid"]), m["move"], t)
        elif (m := _POS.match(line)) is not None:
            t = float(m["t"])
            here = (float(m["x"]), float(m["y"]), float(m["z"]))
            if _finite((t, *here)):
                counter.position(int(m["uid"]), t, here)
        elif (m := _KILLED.match(line)) is not None:
            counter.death(int(m["uid"]))
    for puppet in counter.puppets.values():
        counter.close(puppet, puppet.last_t)
    return counter.episodes, round(counter.seconds, 2)
