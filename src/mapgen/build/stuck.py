"""Stuck episodes: one count per bot's trouble spot, not one per ``stuck`` log line.

The game logs a ``stuck`` line again and again while a bot tries to reach a spot it cannot reach.
An episode starts at a bot's first ``stuck`` line. It ends when that bot is at least ``MOVE_UNITS``
from the episode's first position (seen in a later ``stuck`` line or a ``mapgen_telemetry pos``
line) or when it dies. A ``stuck`` line after the end starts a new episode.

An episode is left out when, at its first ``stuck`` line, the bot's latest director ``bot_timeline``
sample shows ``CINSBotEscort`` with a leader: an escort's unreachable formation slot says nothing
about the map. The timeline's ``bot`` is the player's user id, as in the ``stuck`` line.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

# A bot that moved this far from where an episode began has got free.
MOVE_UNITS = 64.0

_STAMP = r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: "
_NUMBER = r"-?\d+(?:\.\d+)?"
_STUCK = re.compile(
    _STAMP + r'"(?P<name>[^"<]*)<(?P<uid>\d{1,10})><[^>]*><[^>]*>" stuck \(position "'
    r"(?P<x>" + _NUMBER + r") (?P<y>" + _NUMBER + r") (?P<z>" + _NUMBER + r')"\)'
)
_TIMELINE = re.compile(
    _STAMP
    + r"mapgen_director bot_timeline bot=(?P<uid>\d{1,10}) action=(?P<action>\S+) dist=(?P<dist>"
    + _NUMBER
    + r")\b"
)
_ESCORT_ACTION = "CINSBotEscort"
_KILLED = re.compile(_STAMP + r'"[^"<]*<\d{1,10}><[^>]*><[^>]*>" killed "[^"<]*<(?P<uid>\d{1,10})><')
_POS = re.compile(
    _STAMP
    + r"mapgen_telemetry pos uid=(?P<uid>\d{1,10}) .*?\bx=(?P<x>"
    + _NUMBER
    + r") y=(?P<y>"
    + _NUMBER
    + r") z=(?P<z>"
    + _NUMBER
    + r")"
)


def _point(match: re.Match[str]) -> tuple[float, float, float] | None:
    try:
        point = (float(match["x"]), float(match["y"]), float(match["z"]))
    except ValueError:
        return None
    return point if all(math.isfinite(v) for v in point) else None


def count_stuck_episodes(lines: Iterable[str]) -> int:
    """Stuck episodes in the log lines, which must already leave out the director's puppet leader.

    Episodes of bots escorting the leader (per the latest timeline sample) are not counted.
    """
    open_at: dict[int, tuple[float, float, float]] = {}
    escorting: dict[int, bool] = {}
    episodes = 0
    for line in lines:
        if (m := _STUCK.match(line)) is not None:
            here = _point(m)
            if here is None:
                continue
            uid = int(m["uid"])
            start = open_at.get(uid)
            if start is None or math.dist(start, here) >= MOVE_UNITS:
                open_at[uid] = here
                if not escorting.get(uid, False):
                    episodes += 1
        elif (m := _TIMELINE.match(line)) is not None:
            escorting[int(m["uid"])] = m["action"] == _ESCORT_ACTION and float(m["dist"]) != -1
        elif (m := _POS.match(line)) is not None:
            uid = int(m["uid"])
            start = open_at.get(uid)
            here = _point(m)
            if start is not None and here is not None and math.dist(start, here) >= MOVE_UNITS:
                del open_at[uid]
        elif (m := _KILLED.match(line)) is not None:
            open_at.pop(int(m["uid"]), None)
    return episodes
