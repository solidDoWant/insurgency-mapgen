"""Puppet stuck episodes: a puppet with a move order whose position does not change.

The puppets write no ``stuck`` lines, so ``mapgen.build.stuck`` cannot see one that stands still.
This module reads two kinds of line instead. The plugin's ``mapgen_puppet input`` line (once a
game second, only for living puppets) gives the move order and the round time. The
``mapgen_telemetry pos`` line gives the position (every few game seconds). The position lines are
the source because the input lines carry no position. Only uids that have an input line count, so
bots and players are ignored.

A puppet has a move order when its command is a key move (``move=`` is not ``stop``) or when the
plugin set a move input for it (``vel=`` is not zero on the floor plan). The second case covers a
command with an intent: its target is in the intent, so ``move=`` always reads ``stop``. A puppet
that is ordered to stand, or has reached its target, has neither.

An episode starts at a position line when the puppet has had a move order for at least
``WINDOW_SECONDS`` and its position is less than ``MOVE_UNITS`` from its position that long ago. It
ends when the puppet is ``MOVE_UNITS`` or more from the episode's start, when it dies, when its
move order ends, when the round time runs backwards (a round restart), or at the end
of the lines. The seconds of an episode run from its start to its end.

An episode is at a door or window when its start position is within ``NEAR_UNITS`` of the entity's
box on the floor plan and within ``NEAR_HEIGHT`` in height. The nearest box wins and the lower id
wins a tie. The plugin's ``mapgen_puppet door`` lines (entity id, mode, open time) are counted too, and
so is its ``door_states`` line (the doors and windows it watches and their states: one line at the
round start and one at its end; the last one read wins).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from mapgen.build.models import PuppetDoors, PuppetStuckEpisode

# Same distance as for the bots' stuck episodes.
MOVE_UNITS = 64.0
# Game seconds a puppet must have kept a move order without moving that far.
WINDOW_SECONDS = 10.0

_STAMP = r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: "
_NUMBER = r"-?\d+(?:\.\d+)?"
_INPUT = re.compile(
    _STAMP
    + r"mapgen_puppet input uid=(?P<uid>\d{1,10}) move=(?P<move>\S+)(?:.*? vel=(?P<vx>"
    + _NUMBER
    + r"),(?P<vy>"
    + _NUMBER
    + r"),)?.*?\bt=(?P<t>"
    + _NUMBER
    + r")\s*$"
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

# A stuck episode is at a door or window within this distance of its box on the floor plan (the stuck
# distance) and within this height.
NEAR_UNITS = MOVE_UNITS
NEAR_HEIGHT = 72.0

# One door line names its entity by ``hammerid``, or, for a stock entity without one, by its index in
# the BSP entity lump (``bsp``).
_DOOR = re.compile(
    _STAMP
    + r"mapgen_puppet door uid=\d{1,10} (?:hammerid=(?P<hammerid>\d{1,10})|bsp=(?P<bsp>\d{1,10}))"
    + r" mode=(?P<mode>[A-Za-z0-9_]{1,32}) open=(?P<open>"
    + _NUMBER
    + r")\s*$"
)

# The round's lines with the state of every door and window the plugin watches.
_STATES = re.compile(
    _STAMP
    + r"mapgen_puppet door_states watched=(?P<watched>\d{1,6}) hammerid=(?P<hammerid>\d{1,6}) bsp=(?P<bsp>\d{1,6})"
    + r" unnamed=(?P<unnamed>\d{1,6}) closed=(?P<closed>\d{1,6}) opening=(?P<opening>\d{1,6})"
    + r" open=(?P<open>\d{1,6}) closing=(?P<closing>\d{1,6}) broken=(?P<broken>\d{1,6})"
)
_STATE_NAMES = ("closed", "opening", "open", "closing", "broken")

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Obstacle:
    """A door or window box from the map's inventory; ``entity`` is its ``hammerid`` or lump index."""

    entity: int
    kind: str  # door or window
    mins: Point
    maxs: Point


def entity_at(obstacles: Iterable[Obstacle], here: Point) -> Obstacle | None:
    """The obstacle whose box is nearest to ``here`` within the limits; the lower id wins a tie."""
    best: tuple[float, int, Obstacle] | None = None
    for o in obstacles:
        dx = max(o.mins[0] - here[0], 0.0, here[0] - o.maxs[0])
        dy = max(o.mins[1] - here[1], 0.0, here[1] - o.maxs[1])
        dz = max(o.mins[2] - here[2], 0.0, here[2] - o.maxs[2])
        flat = math.hypot(dx, dy)
        if flat > NEAR_UNITS or dz > NEAR_HEIGHT:
            continue
        if best is None or (flat, o.entity) < best[:2]:
            best = (flat, o.entity, o)
    return None if best is None else best[2]


@dataclass
class _Puppet:
    last_t: float = 0.0
    # Round time since which the puppet has had a move order; ``None`` while it is not.
    moving_since: float | None = None
    # (time, position) samples since ``moving_since``, oldest first.
    samples: list[tuple[float, Point]] = field(default_factory=list)
    # Start time and position of the open episode.
    episode: tuple[float, Point] | None = None
    uid: int = 0


def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(v) for v in values)


class _Counter:
    def __init__(self, obstacles: Iterable[Obstacle] = ()) -> None:
        self.obstacles = tuple(obstacles)
        self.found: list[PuppetStuckEpisode] = []
        self.puppets: dict[int, _Puppet] = {}
        self.episodes = 0
        self.seconds = 0.0

    def close(self, puppet: _Puppet, at: float) -> None:
        if puppet.episode is not None:
            seconds = max(0.0, at - puppet.episode[0])
            self.seconds += seconds
            hit = entity_at(self.obstacles, puppet.episode[1])
            self.found.append(
                PuppetStuckEpisode(
                    uid=puppet.uid,
                    start=round(puppet.episode[0], 2),
                    seconds=round(seconds, 2),
                    entity=None if hit is None else hit.entity,
                    kind=None if hit is None else hit.kind,
                    place=[round(v) for v in puppet.episode[1]],
                )
            )
        puppet.episode = None
        puppet.moving_since = None
        puppet.samples.clear()

    def command(self, uid: int, ordered: bool, t: float) -> None:
        puppet = self.puppets.setdefault(uid, _Puppet(uid=uid))
        if t < puppet.last_t:
            self.close(puppet, puppet.last_t)
        puppet.last_t = t
        if not ordered:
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


def is_door_states_line(line: str) -> bool:
    """Whether the line is a puppet ``door_states`` line."""
    return _STATES.match(line) is not None


def read_puppet_lines(
    lines: Iterable[str], obstacles: Iterable[Obstacle] = ()
) -> tuple[list[PuppetStuckEpisode], float, PuppetDoors]:
    """The stuck episodes (with their door or window), their seconds in total, and the door lines."""
    counter = _Counter(obstacles)
    doors = PuppetDoors()
    for line in lines:
        if (m := _INPUT.match(line)) is not None:
            t = float(m["t"])
            if math.isfinite(t):
                pushed = float(m["vx"] or 0) != 0.0 or float(m["vy"] or 0) != 0.0
                counter.command(int(m["uid"]), m["move"] != "stop" or pushed, t)
        elif (m := _POS.match(line)) is not None:
            t = float(m["t"])
            here = (float(m["x"]), float(m["y"]), float(m["z"]))
            if _finite((t, *here)):
                counter.position(int(m["uid"]), t, here)
        elif (m := _KILLED.match(line)) is not None:
            counter.death(int(m["uid"]))
        elif (m := _DOOR.match(line)) is not None and math.isfinite(float(m["open"])):
            doors.total += 1
            doors.modes[m["mode"]] = doors.modes.get(m["mode"], 0) + 1
        elif (m := _STATES.match(line)) is not None:
            doors.watched = int(m["watched"])
            doors.by_hammerid = int(m["hammerid"])
            doors.by_lump = int(m["bsp"])
            doors.unnamed = int(m["unnamed"])
            doors.states = {name: int(m[name]) for name in _STATE_NAMES}
    for puppet in counter.puppets.values():
        counter.close(puppet, puppet.last_t)
    doors.modes = dict(sorted(doors.modes.items()))
    found = sorted(counter.found, key=lambda e: (e.start, e.uid))
    return found, round(counter.seconds, 2), doors


def count_puppet_stuck(lines: Iterable[str]) -> tuple[int, float]:
    """The puppet stuck episodes in the log lines, and their seconds in total (2 decimals)."""
    found, seconds, _ = read_puppet_lines(lines)
    return len(found), seconds
