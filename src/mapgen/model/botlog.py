"""Dedicated-server bot logs as events in map coordinates.

The stock server logs three things we use: `killed` lines (killer, victim,
teams, weapon and one position, the victim's), `stuck` lines (bot, position,
duration and the path goal) and `Round_Win`. It logs no captures, so stage
boundaries come from the `<log>.stages` file next to the log when there is one
(one `HH:MM:SS stage N` line per stage start; `#` lines are notes). Without it,
each event goes to the stage whose objective is nearest in the horizontal plane.
The method used is recorded in the output. Times are read as times of day, so a
log that runs past midnight is not supported.

Lines that do not parse are counted and skipped.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

SCHEMA_VERSION: Final = 1
STAGES_SUFFIX: Final = ".stages"

_STAMP = r"L (?P<mo>\d\d)/(?P<da>\d\d)/(?P<yr>\d{4}) - (?P<h>\d\d):(?P<mi>\d\d):(?P<s>\d\d): "
_STAMP_ANY = re.compile(r"^" + _STAMP)
_NUMBER = r"-?\d+(?:\.\d+)?"
_PLAYER = r'"(?P<{n}>[^"<]*)<\d+><[^>]*><(?P<{n}_team>#?[^>]*)>"'
_KILL = re.compile(
    "^"
    + _STAMP
    + _PLAYER.format(n="killer")
    + " killed "
    + _PLAYER.format(n="victim")
    + r' with "(?P<weapon>[^"]*)" at \((?P<x>'
    + _NUMBER
    + r"), (?P<y>"
    + _NUMBER
    + r"), (?P<z>"
    + _NUMBER
    + r")\)\s*$"
)
_STUCK = re.compile(
    "^"
    + _STAMP
    + r'"(?P<bot>[^"<]*)<\d+><[^>]*><(?P<team>[^>]*)>" stuck \(position "(?P<x>'
    + _NUMBER
    + r") (?P<y>"
    + _NUMBER
    + r") (?P<z>"
    + _NUMBER
    + r')"\) \(duration "(?P<duration>'
    + _NUMBER
    + r')"\)(?:.*path_goal \( "(?P<gx>'
    + _NUMBER
    + r") (?P<gy>"
    + _NUMBER
    + r") (?P<gz>"
    + _NUMBER
    + r')" \))?'
)
_ROUND_WIN = re.compile("^" + _STAMP + r'.*"Round_Win"')
_TEAM = re.compile(r"#Team_\w+")
_MAX_STAGE_DIGITS = 9
_LOOKBACK = 12 * 3600
_STAGE_START = re.compile(r"^(\d\d):(\d\d):(\d\d) stage (\d+)\s*$")
# Complete lines that carry nothing we use (joins, leaves, the file header).
_IGNORED = re.compile(
    "^"
    + _STAMP
    + r'(?:Log file (?:started|closed)|"[^"]*" (?:connected, address|entered the game|joined team|disconnected))'
)


class BotLogError(ValueError):
    """The log or its stages file cannot be read."""


def _seconds(h: str, m: str, s: str) -> int:
    return int(h) * 3600 + int(m) * 60 + int(s)


def _log_time(match: re.Match[str]) -> int:
    """Seconds since the proleptic Gregorian day 1, so times order across midnight and month ends."""
    try:
        day = date(int(match["yr"]), int(match["mo"]), int(match["da"])).toordinal()
    except ValueError:
        day = 0
    return day * 86400 + _seconds(match["h"], match["mi"], match["s"])


def _starts_in_log_time(starts: Sequence[tuple[int, int]], log_begin: int) -> list[tuple[int, int]]:
    """Place each time-of-day stage start in the 24 hours that begin 12 hours before the log does.

    The stages file has no dates; the log's own dates decide the day. A round
    is shorter than a day, and a stage may start a little before the log's
    first line, so each start has one place that fits."""
    window = log_begin - _LOOKBACK
    placed = [(window + (second - window) % 86400, stage) for second, stage in starts]
    return sorted(placed)


def read_stage_starts(path: Path) -> list[tuple[int, int]]:
    """`(second of day, stage)` pairs from a stages file, in file order."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise BotLogError(f"{path}: cannot read the stages file ({error})") from error
    starts = []
    for line in text.splitlines():
        match = _STAGE_START.match(line)
        if match is not None:
            if len(match.group(4)) > _MAX_STAGE_DIGITS:
                raise BotLogError(f"{path}: stage number is too long to be a stage index: {line[:40]!r}")
            starts.append((_seconds(*match.group(1, 2, 3)), int(match.group(4))))
    return sorted(starts)


def stage_from_starts(second: int, starts: Sequence[tuple[int, int]]) -> int | None:
    """The stage that began last at or before `second`, or None before the first start."""
    current = None
    for begin, stage in starts:
        if begin <= second:
            current = stage
    return current


def stage_from_position(position: tuple[float, float], objectives: Mapping[int, tuple[float, float]]) -> int | None:
    """The stage whose objective is nearest to `position` (ties go to the lower stage)."""
    best: tuple[float, int] | None = None
    for stage in sorted(objectives):
        ox, oy = objectives[stage]
        distance = math.hypot(ox - position[0], oy - position[1])
        if best is None or distance < best[0]:
            best = (distance, stage)
    return None if best is None else best[1]


def _finite(text: str) -> float:
    """A float that JSON can hold; ValueError for text that overflows to infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text[:20]}... does not fit a float")
    return value


def _team(text: str) -> str:
    return text.removeprefix("#Team_").lower()


def parse_log(
    text: str,
    objectives: Mapping[int, tuple[float, float]],
    starts: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Events from the log text.

    `objectives` maps stage to the objective's (x, y); `starts` are the stage
    starts from the stages file, or None to assign every event by position."""
    kills: list[dict[str, object]] = []
    stuck: list[dict[str, object]] = []
    rounds: list[dict[str, object]] = []
    skipped = 0
    lines = 0

    first = next((m for line in text.splitlines() if (m := _STAMP_ANY.match(line)) is not None), None)
    log_begin = 0 if first is None else _log_time(first)
    # `second` counts from midnight of the log's first day, so it keeps rising past midnight.
    origin = log_begin - log_begin % 86400
    placed = None if not starts else _starts_in_log_time(starts, log_begin)

    def stage_of(second: int, position: tuple[float, float] | None) -> int | None:
        if placed:
            found = stage_from_starts(second + origin, placed)
            if found is not None:
                return found
        return None if position is None else stage_from_position(position, objectives)

    for line in text.splitlines():
        if not line.strip():
            continue
        lines += 1
        if (match := _KILL.match(line)) is not None:
            second = _log_time(match) - origin
            try:
                position = (_finite(match["x"]), _finite(match["y"]), _finite(match["z"]))
            except ValueError:
                skipped += 1
                continue
            kills.append(
                {
                    "second": second,
                    "stage": stage_of(second, position[:2]),
                    "killer": match["killer"],
                    "killer_team": _team(match["killer_team"]),
                    "killer_position": None,
                    "victim": match["victim"],
                    "victim_team": _team(match["victim_team"]),
                    "victim_position": list(position),
                    "weapon": re.sub(r"<\d+>$", "", match["weapon"]),
                }
            )
        elif (match := _STUCK.match(line)) is not None:
            second = _log_time(match) - origin
            try:
                position = (_finite(match["x"]), _finite(match["y"]), _finite(match["z"]))
                goal = (
                    None if match["gx"] is None else [_finite(match["gx"]), _finite(match["gy"]), _finite(match["gz"])]
                )
                duration = _finite(match["duration"])
            except ValueError:
                skipped += 1
                continue
            stuck.append(
                {
                    "second": second,
                    "stage": stage_of(second, position[:2]),
                    "bot": match["bot"],
                    "team": _team(match["team"]),
                    "position": list(position),
                    "path_goal": goal,
                    "duration": duration,
                }
            )
        elif (match := _ROUND_WIN.match(line)) is not None:
            second = _log_time(match) - origin
            team = _TEAM.search(line)
            rounds.append(
                {
                    "second": second,
                    "stage": stage_of(second, None),
                    "winner": None if team is None else _team(team.group(0)),
                }
            )
        elif _IGNORED.match(line) is None:
            skipped += 1
    events = (
        [{"kind": "kill", "position": k["victim_position"], **k} for k in kills]
        + [{"kind": "death", "position": k["victim_position"], **k} for k in kills]
        + [{"kind": "stuck", **s} for s in stuck]
    )
    events.sort(key=lambda e: (e["second"], e["kind"], str(e.get("victim", e.get("bot")))))
    return {
        "version": SCHEMA_VERSION,
        "stage_method": "stages-file" if starts else "objective-position",
        "lines": lines,
        "skipped_lines": skipped,
        "kills": kills,
        "stuck": stuck,
        "rounds": rounds,
        "events": events,
    }


def read_log(path: Path, objectives: Mapping[int, tuple[float, float]]) -> dict[str, Any]:
    """Parse a log file, using `<log>.stages` next to it when it exists."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise BotLogError(f"{path}: cannot read the log ({error})") from error
    stages = path.with_name(path.name + STAGES_SUFFIX)
    starts = read_stage_starts(stages) if stages.is_file() else None
    return parse_log(text, objectives, starts)
