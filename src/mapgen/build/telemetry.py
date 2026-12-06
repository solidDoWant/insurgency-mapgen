"""Reading the ``mapgen_telemetry`` game-log lines of a round.

The plugin (``images/builder/sourcemod``) writes ``mapgen_telemetry <event> key=value ...`` lines;
the director plugin's ``mapgen_director wave ...`` lines give the reinforcement waves, and its
``mapgen_director cache_charge ...`` lines tell which caches a planted charge destroyed, and its
``mapgen_director leader_area ...`` lines name the nav area of the puppet leader in each stage, and its
``mapgen_director bot_timeline ...`` lines give each Security bot's action, distance to the leader and
escort-target state every few game seconds.
A ``pos`` line may carry the bot's eye angles (``pitch`` and ``yaw``, in degrees); lines from before the plugin
logged them have neither and still read. ``weapon_fire`` and ``death`` lines list when a player fired and died.
The log is untrusted input: a line that does not parse, or has a missing, non-finite or out-of-range
value, is skipped and counted, and never stops the build.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from mapgen.build.models import BotSegment, BotTimeline, CacheCause, CacheFall, Capture, LeaderArea, StageWaves
from mapgen.model.nav import NavFormatError, load_nav
from mapgen.model.objectives import AreaLocator

# The puppet leader that ``mapgen_director`` adds is not a measured bot; its uid comes from these lines.
_LEADER = re.compile(r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: mapgen_director leader uid=(?P<uid>\d{1,10}) ")
_WAVE = re.compile(r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: mapgen_director wave(?P<rest>.*)$")
_CHARGE = re.compile(r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: mapgen_director cache_charge(?P<rest>.*)$")
_LEADER_AREA = re.compile(r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: mapgen_director leader_area(?P<rest>.*)$")
_TIMELINE = re.compile(r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: mapgen_director bot_timeline(?P<rest>.*)$")
_ROUND_WIN = re.compile(r'^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: .*"Round_Win"')
_WIN_TEAM = re.compile(r"#Team_(\w+)")
_ACTION = re.compile(r"^[A-Za-z0-9_]{1,40}$")
_LINE = re.compile(r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: mapgen_telemetry (?P<event>\S+)(?P<rest>.*)$")
MAX_LINE = 512
MAX_STAGE = 255
MAX_AREA = 4_294_967_295
MAX_COORD = 1_000_000.0
MAX_TIME = 10_000_000.0
MAX_UID = 1_000_000_000
# Source eye angles: pitch is clamped to +-90 degrees; yaw is a heading, at most one turn either way.
MAX_PITCH = 90.0
MAX_YAW = 360.0
_REQUIRED: dict[str, tuple[str, ...]] = {
    "stage_start": ("i",),
    "stage_end": ("i", "reason"),
    "captured": ("i", "team", "t"),
    "destroyed": ("i", "team", "t"),
    "tick_interval": ("s",),
    "weapon_fire": ("uid", "team", "t"),
    "death": ("uid", "team", "t"),
    "pos": ("uid", "team", "x", "y", "z", "t"),
    "wave": ("n", "respawned", "stage", "t"),
    "cache_charge": ("stage", "bot", "t"),
    "leader_area": ("stage", "area", "length"),
    "bot_timeline": ("bot", "action", "dist", "has_target", "t"),
}
# Bots on a team; a wave never respawns more.
MAX_TEAM = 64


@dataclass
class Sample:
    uid: int
    team: int
    x: float
    y: float
    z: float
    t: float
    pitch: float | None = None
    yaw: float | None = None


@dataclass
class PlayerEvent:
    """A ``weapon_fire`` or ``death`` line: the player's user id and team, and the round time."""

    uid: int
    team: int
    t: float


@dataclass
class GameRoundSpan:
    """One game round inside a round's lines: ``lines[start:end]`` of the list given to ``parse_round``.

    ``winner`` is the team of the round's ``Round_Win`` line and ``ended`` is ``round_win`` when there was one;
    a game round the log cut off has ``ended`` ``open`` and no winner. A game round that ended with a win stops at
    that line.
    """

    stages_reached: int
    captures: list[Capture]
    winner: str | None
    ended: str
    start: int
    end: int


@dataclass
class RoundTelemetry:
    """What one round's lines say; ``stages_reached`` is ``None`` when the round has no valid plugin line.

    ``stages_reached`` is the count of the first full game round (the first that begins at ``stage_start i=0``).
    """

    stages_reached: int | None = None
    captures: list[Capture] = field(default_factory=list)
    samples: list[Sample] = field(default_factory=list)
    skipped: int = 0
    tick_interval: float | None = None
    waves: list[StageWaves] = field(default_factory=list)
    caches: list[CacheFall] = field(default_factory=list)
    bot_timeline: list[BotTimeline] = field(default_factory=list)
    leader_areas: list[LeaderArea] = field(default_factory=list)
    fires: list[PlayerEvent] = field(default_factory=list)
    deaths: list[PlayerEvent] = field(default_factory=list)
    game_rounds: list[GameRoundSpan] = field(default_factory=list)


@dataclass
class _TimelineSample:
    bot: int
    action: str
    dist: float | None
    has_target: bool
    t: float


class _Bad(ValueError):
    pass


def _number(fields: dict[str, str], key: str, limit: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise _Bad(key) from exc
    if not math.isfinite(value) or abs(value) > limit:
        raise _Bad(key)
    return value


def _integer(fields: dict[str, str], key: str, limit: int) -> int:
    value = _number(fields, key, limit)
    if value != int(value):
        raise _Bad(key)
    return int(value)


def _fields(event: str, rest: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for token in rest.split():
        key, sep, value = token.partition("=")
        if not sep or not key:
            raise _Bad(token)
        out[key] = value
    if any(key not in out for key in _REQUIRED[event]):
        raise _Bad(event)
    return out


@dataclass
class _Event:
    kind: str
    stage: int = 0
    t: float = 0.0
    sample: Sample | None = None
    seconds: float | None = None
    player: PlayerEvent | None = None


def _angles(fields: dict[str, str]) -> tuple[float | None, float | None]:
    """The eye angles of a ``pos`` line: both or neither, each within its limit."""
    if "pitch" not in fields and "yaw" not in fields:
        return None, None
    if "pitch" not in fields or "yaw" not in fields:
        raise _Bad("angles")
    return _number(fields, "pitch", MAX_PITCH), _number(fields, "yaw", MAX_YAW)


def _read(line: str, match: re.Match[str]) -> _Event:
    """The values of one plugin line; raises ``_Bad`` when it does not parse."""
    event = match["event"]
    if len(line) > MAX_LINE or event not in _REQUIRED:
        raise _Bad(line[:40])
    fields = _fields(event, match["rest"])
    if event == "pos":
        pitch, yaw = _angles(fields)
        sample = Sample(
            uid=_integer(fields, "uid", MAX_UID),
            team=_integer(fields, "team", 255),
            x=_number(fields, "x", MAX_COORD),
            y=_number(fields, "y", MAX_COORD),
            z=_number(fields, "z", MAX_COORD),
            t=_number(fields, "t", MAX_TIME),
            pitch=pitch,
            yaw=yaw,
        )
        return _Event(event, sample=sample)
    if event in ("weapon_fire", "death"):
        player = PlayerEvent(
            uid=_integer(fields, "uid", MAX_UID),
            team=_integer(fields, "team", 255),
            t=_number(fields, "t", MAX_TIME),
        )
        if player.uid < 0 or player.team < 0 or player.t < 0:
            raise _Bad(event)
        return _Event(event, player=player)
    if event == "tick_interval":
        seconds = _number(fields, "s", 1.0)
        if seconds <= 0:
            raise _Bad("s")
        return _Event(event, seconds=seconds)
    stage = _integer(fields, "i", MAX_STAGE)
    if stage < 0:
        raise _Bad("i")
    if event in ("captured", "destroyed"):
        _integer(fields, "team", 255)
        return _Event(event, stage=stage, t=_number(fields, "t", MAX_TIME))
    return _Event(event, stage=stage)


def _wave(line: str, rest: str) -> tuple[int, int]:
    """The stage and respawned count of one ``wave`` line; raises ``_Bad`` when it does not parse."""
    if len(line) > MAX_LINE:
        raise _Bad(line[:40])
    fields = _fields("wave", rest)
    if _integer(fields, "n", 1_000_000) < 1:
        raise _Bad("n")
    respawned = _integer(fields, "respawned", MAX_TEAM)
    stage = _integer(fields, "stage", MAX_STAGE)
    if respawned < 0 or stage < 0 or _number(fields, "t", MAX_TIME) < 0:
        raise _Bad("wave")
    return stage, respawned


def _leader_area(line: str, rest: str) -> LeaderArea:
    """The stage, nav area and walk length of one ``leader_area`` line; raises ``_Bad`` when it does not parse."""
    if len(line) > MAX_LINE:
        raise _Bad(line[:40])
    fields = _fields("leader_area", rest)
    stage = _integer(fields, "stage", MAX_STAGE)
    area = _integer(fields, "area", MAX_AREA)
    length = _number(fields, "length", MAX_COORD * 100)
    if stage < 0 or area < 0 or length < 0:
        raise _Bad("leader_area")
    return LeaderArea(stage=stage, area=area, length=round(length, 1))


def _charge(line: str, rest: str) -> int:
    """The stage of one ``cache_charge`` line; raises ``_Bad`` when it does not parse."""
    if len(line) > MAX_LINE:
        raise _Bad(line[:40])
    fields = _fields("cache_charge", rest)
    stage = _integer(fields, "stage", MAX_STAGE)
    if stage < 0 or _integer(fields, "bot", 1_000_000_000) < 0 or _number(fields, "t", MAX_TIME) < 0:
        raise _Bad("cache_charge")
    return stage


def _timeline(line: str, rest: str) -> _TimelineSample:
    """One ``bot_timeline`` line; raises ``_Bad`` when it does not parse.

    ``dist`` is -1 when the bot has no leader, which reads as ``None``.
    """
    if len(line) > MAX_LINE:
        raise _Bad(line[:40])
    fields = _fields("bot_timeline", rest)
    action = fields["action"]
    has_target = _integer(fields, "has_target", 1)
    dist = _number(fields, "dist", MAX_COORD)
    t = _number(fields, "t", MAX_TIME)
    bot = _integer(fields, "bot", 1_000_000_000)
    if _ACTION.match(action) is None or has_target < 0 or bot < 0 or t < 0 or (dist < 0 and dist != -1):
        raise _Bad("bot_timeline")
    return _TimelineSample(bot, action, None if dist < 0 else dist, bool(has_target), t)


def summarise_timeline(samples: Sequence[_TimelineSample]) -> list[BotTimeline]:
    """Per-bot summaries of timeline samples (in log order), sorted by bot."""
    by_bot: dict[int, list[_TimelineSample]] = {}
    for sample in samples:
        by_bot.setdefault(sample.bot, []).append(sample)
    out = []
    for bot, rows in sorted(by_bot.items()):
        segments: list[BotSegment] = []
        for row in rows:
            last = segments[-1] if segments else None
            if (
                last is not None
                and (last.action, last.has_target) == (row.action, row.has_target)
                and row.t >= last.until
            ):
                last.until = row.t
                if row.dist is not None:
                    last.dist_min = row.dist if last.dist_min is None else min(last.dist_min, row.dist)
                    last.dist_max = row.dist if last.dist_max is None else max(last.dist_max, row.dist)
            else:
                segments.append(BotSegment(row.t, row.t, row.action, row.has_target, row.dist, row.dist))
        dists = [r.dist for r in rows if r.dist is not None]
        actions: dict[str, int] = {}
        for row in rows:
            actions[row.action] = actions.get(row.action, 0) + 1
        out.append(
            BotTimeline(
                bot=bot,
                samples=len(rows),
                actions=dict(sorted(actions.items())),
                with_target=sum(1 for r in rows if r.has_target),
                closest=round(min(dists), 1) if dists else None,
                last_dist=round(dists[-1], 1) if rows[-1].dist is not None else None,
                segments=segments,
            )
        )
    return out


def _director_line(
    line: str,
    result: RoundTelemetry,
    waves: dict[int, tuple[int, int]],
    charged: set[int],
    timeline: list[_TimelineSample],
) -> bool:
    """Reads a director ``wave``, ``cache_charge``, ``leader_area`` or ``bot_timeline`` line; ``False`` for others.

    A director line that does not parse counts in ``result.skipped``.
    """
    charge = _CHARGE.match(line)
    wave = _WAVE.match(line)
    tick = _TIMELINE.match(line)
    area = _LEADER_AREA.match(line)
    if charge is None and wave is None and tick is None and area is None:
        return False
    try:
        if area is not None:
            found = _leader_area(line, area["rest"])
            if all(known.stage != found.stage for known in result.leader_areas):
                result.leader_areas.append(found)
        elif tick is not None:
            timeline.append(_timeline(line, tick["rest"]))
        elif charge is not None:
            charged.add(_charge(line, charge["rest"]))
        elif wave is not None:
            stage, respawned = _wave(line, wave["rest"])
            count, total_respawned = waves.get(stage, (0, 0))
            waves[stage] = (count + 1, total_respawned + respawned)
    except _Bad:
        result.skipped += 1
    return True


class _GameTracker:
    """The game round being read: its completed stages, captures, win and first line."""

    def __init__(self) -> None:
        self.done: set[int] = set()
        self.captures: list[Capture] = []
        self.winner: str | None = None
        self.won_at: int | None = None
        self.begin = 0
        self.zero = False
        # For each closed game round: whether it began at ``stage_start i=0``.
        self.from_zero: list[bool] = []

    def win(self, line: str, index: int) -> None:
        if self.won_at is None:
            team = _WIN_TEAM.search(line)
            self.winner = None if team is None else team[1].lower()
            self.won_at = index

    def complete(self, result: RoundTelemetry, event: _Event, charged: set[int]) -> None:
        """Counts the first completion of ``event.stage`` in this game round."""
        self.done.add(event.stage)
        capture = Capture(stage=event.stage, t=round(event.t, 2))
        self.captures.append(capture)
        result.captures.append(capture)
        if event.kind == "destroyed":
            by: CacheCause = "charge" if event.stage in charged else "damage"
            result.caches.append(CacheFall(stage=event.stage, t=round(event.t, 2), by=by))

    def restarts(self, stage: int) -> bool:
        """Whether a start of ``stage`` begins a new game round.

        The game restarts the round a second after map start, before anything is played, so the log
        starts stage 0 twice. A start of stage 0 begins a new game round only once the current one has
        an objective completed or a winner. Otherwise the log's whole-second stamps would decide whether
        an empty game round before the real one is counted.
        """
        return stage == 0 and bool(self.done or self.won_at is not None)

    def start(self, stage: int, index: int) -> None:
        """Notes a start of ``stage`` at line ``index``; a repeated start of stage 0 moves the game round's
        first line there, so the round's lines and minutes begin at the restart."""
        if stage == 0 and self.zero and not self.done and self.won_at is None:
            self.begin = index
        self.zero = self.zero or stage == 0

    def close(self, result: RoundTelemetry, end: int) -> None:
        """Ends the game round at line ``end`` (or its win line) and begins the next one there."""
        result.game_rounds.append(
            GameRoundSpan(
                stages_reached=len(self.done),
                captures=self.captures,
                winner=self.winner,
                ended="open" if self.won_at is None else "round_win",
                start=self.begin,
                end=end if self.won_at is None else self.won_at + 1,
            )
        )
        self.from_zero.append(self.zero)
        self.done, self.captures, self.winner, self.won_at = set(), [], None, None
        self.begin, self.zero = end, True


def parse_round(lines: Iterable[str]) -> RoundTelemetry:
    """Stages reached, captures and position samples from one round's log lines, in log order.

    A game round starts at ``stage_start i=0``; the game restarts after a win, and one round of the engine can hold
    several. ``game_rounds`` lists them in log order, each with its own ``stages_reached`` (the objectives completed:
    a capture or a destroyed cache, each stage once; a counterattack stage is a stage like any other), its
    captures, its ``Round_Win`` winner and where it ends. ``stages_reached`` is the count of the first game round
    that began at ``stage_start i=0``, or of the first one when none did, so that it counts what the simulator's one
    game round counts. ``captures`` holds the first completion of each stage in each game round. ``samples`` leave
    out the director's puppet leader. ``waves`` sums the director's reinforcement waves and the bots they
    respawned per stage over the game rounds, sorted by stage. ``caches`` holds each counted ``destroyed``
    stage, in log order, with ``by`` ``charge`` when a ``cache_charge`` line of that stage came earlier in
    the same game round and ``damage`` otherwise. ``bot_timeline`` summarises the director's per-bot
    timeline lines (see ``summarise_timeline``). ``fires`` and ``deaths`` list the ``weapon_fire`` and
    ``death`` lines in log order, without the puppet leader. A line that does not parse counts in ``skipped``.
    """
    lines = list(lines)
    leaders = {int(m["uid"]) for line in lines if (m := _LEADER.match(line)) is not None}
    result = RoundTelemetry()
    seen = False
    games = _GameTracker()
    waves: dict[int, tuple[int, int]] = {}
    charged: set[int] = set()
    timeline: list[_TimelineSample] = []
    for index, line in enumerate(lines):
        if _director_line(line, result, waves, charged, timeline):
            continue
        if _ROUND_WIN.match(line) is not None:
            games.win(line, index)
            continue
        match = _LINE.match(line)
        if match is None:
            continue
        try:
            event = _read(line, match)
        except _Bad:
            result.skipped += 1
            continue
        seen = True
        if event.kind == "stage_start":
            if games.restarts(event.stage):
                games.close(result, index)
                charged.clear()
            games.start(event.stage, index)
        elif event.kind in ("captured", "destroyed") and event.stage not in games.done:
            games.complete(result, event, charged)
        elif event.kind == "tick_interval":
            result.tick_interval = event.seconds
        elif event.player is not None and event.player.uid not in leaders:
            (result.fires if event.kind == "weapon_fire" else result.deaths).append(event.player)
        elif event.sample is not None and event.sample.uid not in leaders:
            result.samples.append(event.sample)
    if seen:
        games.close(result, len(lines))
        full = [g for g, zero in zip(result.game_rounds, games.from_zero, strict=True) if zero]
        result.stages_reached = (full or result.game_rounds)[0].stages_reached
    result.bot_timeline = summarise_timeline(timeline)
    result.leader_areas.sort(key=lambda found: found.stage)
    result.waves = [StageWaves(stage=s, waves=w, respawned=r) for s, (w, r) in sorted(waves.items())]
    return result


def locate(nav: Path) -> AreaLocator | None:
    """The area locator for a nav file; ``None`` when the file is missing or does not parse."""
    try:
        return AreaLocator(load_nav(nav))
    except (OSError, NavFormatError, ValueError):
        return None


def telemetry_lines(samples: Sequence[Sample], locator: AreaLocator | None) -> list[str]:
    """One JSON line per sample, sorted by ``(t, uid)``; x, y and z in whole units, the nav area from the nav file."""
    lines = []
    for sample in sorted(samples, key=lambda s: (s.t, s.uid)):
        x, y, z = round(sample.x), round(sample.y), round(sample.z)
        area = None if locator is None else locator.under((float(x), float(y), float(z)))
        record = {"area": area, "t": sample.t, "team": sample.team, "uid": sample.uid, "x": x, "y": y, "z": z}
        lines.append(json.dumps(record, sort_keys=True))
    return lines


def write_telemetry(path: Path, samples: Sequence[Sample], locator: AreaLocator | None) -> None:
    path.write_text("".join(line + "\n" for line in telemetry_lines(samples, locator)), encoding="utf-8")
