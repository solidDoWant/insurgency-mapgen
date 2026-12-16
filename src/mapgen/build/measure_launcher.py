"""The launcher lines of an engine measurement run: how a launcher's round flies, arms and spreads.

Each try of the ``launcher_fire`` step is one shot of a launcher ``weapon``, fired along the damage lane of
fixture_measure. Its ``try`` names what the shot was for (``TRIES``) and ``distance`` the try's distance in
units: ``flight``, a level shot toward a target puppet ``distance`` units away (1000, 2000 or 3000);
``wall``, a level shot at a wall ``distance`` units ahead of the eye (inside the arming distance);
``puppet``, a shot at the chest of a target puppet ``distance`` units away;
``puppet_enemy``, the same with a target puppet on the other team;
``spread_still`` and ``spread_move``, level shots at a wall ``distance`` units away, standing or strafing;
``spread_aimed_still`` and ``spread_aimed_move``, the same with the aim button held (iron sights). ``shot`` numbers the
shots of one weapon, try and distance.

Three kinds of line make up one shot, all with ``map``, ``uid``, ``weapon``, ``try``, ``distance`` and ``shot``:

- ``launcher_tick``: the round's origin (``x``, ``y``, ``z``) and velocity (``vx``, ``vy``, ``vz``) in one
  command, ``t`` seconds after the shot. Only flight, wall and puppet tries log them.
- ``launcher_event``: one ``event`` of the round (``EVENTS``) at ``t``, with a position and a velocity:
  ``spawn`` (the round was first seen), ``bounce``, ``detonate`` (the game's grenade_detonate event),
  ``removed`` (the round is gone; its last seen position), ``live`` (the watch ended with the round still
  there) and ``hurt`` (a puppet took ``damage``; ``victim`` is ``target`` or ``shooter`` and the position
  is the victim's). ``victim`` is ``none`` and ``damage`` 0 on every other event.
- ``launcher_shot``: the end of the shot, after its ticks and events: the shooter's ``stance``, horizontal
  ``speed``, eye (``eye_x``, ``eye_y``, ``eye_z``) and view (``pitch``, down positive as the engine gives it,
  and ``yaw``) at the shot, the round's classname (``round``, ``none`` when no round appeared), the
  ``outcome`` (``OUTCOMES``: ``detonated``, ``removed`` without a detonation, ``live`` or ``none``), whether
  it ``bounced`` (the plugin's flag, or a bounce in the velocity between two ticks' positions) and the
``damage`` the target and the ``self_damage`` the shooter took.

``rows`` gives one row for each weapon, try and distance of the flight, wall and puppet tries: the shots,
the count of each outcome and of the shots that bounced, the round classnames, and the medians of the
target and shooter damage, the launch speed (the speed at the spawn event), the ``drop`` (how far below the
eye the round was when it had flown ``distance`` units across the floor, from the ticks; flight tries only),
the ``detonate_distance`` (across the floor from the eye to the detonation) and the ``flight_seconds`` (to
the detonation, or to the removal). A median over no value is null. ``spread_rows`` gives one row for each
weapon and spread try: the shots, the rounds seen, the median shooter speed, and the median and largest
``launch_angle`` (degrees between the view and the round's velocity at its spawn event) and
``impact_yaw`` (degrees across the floor between the view and the line from the eye to the detonation or
the last seen point). The angle at the spawn is the spread even for a round that falls short of the wall.
The rows are sorted, so the same lines give the same bytes. The reader works on already parsed
``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls it for the ``KINDS``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from mapgen.stats import median

TICK_KIND = "launcher_tick"
EVENT_KIND = "launcher_event"
SHOT_KIND = "launcher_shot"
KINDS = (TICK_KIND, EVENT_KIND, SHOT_KIND)
TRIES = (
    "flight",
    "wall",
    "puppet",
    "spread_still",
    "spread_move",
    "puppet_enemy",
    "spread_aimed_still",
    "spread_aimed_move",
)
SPREAD_TRIES = ("spread_still", "spread_move", "spread_aimed_still", "spread_aimed_move")
EVENTS = ("spawn", "bounce", "detonate", "removed", "live", "hurt")
VICTIMS = ("none", "target", "shooter")
OUTCOMES = ("detonated", "removed", "live", "none")
MAX_COORD = 32768.0
MAX_SPEED = 100000.0
MAX_SECONDS = 600.0
MAX_DAMAGE = 1000000
MAX_SHOTS = 1000
MAX_TICKS = 10000
# The plugin's bounce rule: a round that was at least this fast and turned back, or kept less than this share.
BOUNCE_SPEED = 100.0
BOUNCE_SHARE = 0.5
STANCES = ("0", "1", "2")
_SHOT = ("map", "uid", "weapon", "try", "distance", "shot")
_POINT = ("t", "x", "y", "z", "vx", "vy", "vz")
FIELDS = {
    TICK_KIND: frozenset({*_SHOT, *_POINT}),
    EVENT_KIND: frozenset({*_SHOT, *_POINT, "event", "victim", "damage"}),
    SHOT_KIND: frozenset(
        {
            *_SHOT,
            "stance",
            "speed",
            "eye_x",
            "eye_y",
            "eye_z",
            "pitch",
            "yaw",
            "round",
            "outcome",
            "bounced",
            "damage",
            "self_damage",
        }
    ),
}


class LauncherError(ValueError):
    """A launcher line that is not valid."""


def _number(fields: Mapping[str, str], key: str, low: float, high: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise LauncherError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise LauncherError(f"{key} must be from {low} to {high}: {fields[key]!r}")
    return value


def _count(fields: Mapping[str, str], key: str, high: int) -> int:
    if not fields[key].isdigit() or int(fields[key]) > high:
        raise LauncherError(f"{key} must be a whole number from 0 to {high}: {fields[key]!r}")
    return int(fields[key])


def _one_of(fields: Mapping[str, str], key: str, allowed: tuple[str, ...]) -> str:
    if fields[key] not in allowed:
        raise LauncherError(f"{key} must be one of {list(allowed)}: {fields[key]!r}")
    return fields[key]


def _forward(pitch: float, yaw: float) -> tuple[float, float, float]:
    """The unit view vector of an engine view: pitch down positive, yaw from +x toward +y."""
    p, y = math.radians(pitch), math.radians(yaw)
    return (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))


def _angle(a: tuple[float, float, float], b: tuple[float, float, float]) -> float | None:
    length = math.hypot(*a) * math.hypot(*b)
    if length == 0.0:
        return None
    cosine = sum(x * y for x, y in zip(a, b, strict=True)) / length
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


@dataclass(frozen=True)
class _Point:
    t: float
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float


def _point(fields: Mapping[str, str]) -> _Point:
    coords = [_number(fields, key, -MAX_COORD, MAX_COORD) for key in ("x", "y", "z")]
    speeds = [_number(fields, key, -MAX_SPEED, MAX_SPEED) for key in ("vx", "vy", "vz")]
    return _Point(_number(fields, "t", 0.0, MAX_SECONDS), *coords, *speeds)


@dataclass
class _Pending:
    ticks: list[_Point] = field(default_factory=list)
    events: list[tuple[str, _Point]] = field(default_factory=list)


@dataclass(frozen=True)
class _Shot:
    weapon: str
    kind: str
    distance: int
    round: str
    outcome: str
    bounced: bool
    damage: int
    self_damage: int
    speed: float
    launch_speed: float | None
    launch_angle: float | None
    impact_yaw: float | None
    drop: float | None
    drop_extrapolated: bool
    detonate_distance: float | None
    flight_seconds: float | None


# The shortest share of a try's distance a falling round must have flown for its drop to be extrapolated.
MIN_EXTRAPOLATED_SHARE = 0.4
MIN_EXTRAPOLATED_TICKS = 4


def _drop(eye: tuple[float, float, float], ticks: list[_Point], distance: float) -> tuple[float, bool] | None:
    """How far below the eye the round was where it first had flown `distance` units across the floor, and
    whether that is extrapolated.

    A round that hits the floor before `distance` (a 40 mm round fired level from the eye) gets its drop
    from a parabola of height over distance across, fitted to the ticks of its fall.
    """
    before: tuple[float, float] | None = None
    ordered = sorted(ticks, key=lambda p: p.t)
    for tick in ordered:
        across = math.hypot(tick.x - eye[0], tick.y - eye[1])
        if across >= distance:
            if before is None or across == before[0]:
                return eye[2] - tick.z, False
            share = (distance - before[0]) / (across - before[0])
            return eye[2] - (before[1] + share * (tick.z - before[1])), False
        before = (across, tick.z)
    falling: list[tuple[float, float]] = []
    for tick in ordered:
        across = math.hypot(tick.x - eye[0], tick.y - eye[1])
        if falling and (across <= falling[-1][0] or tick.z >= falling[-1][1]):
            break
        falling.append((across, tick.z))
    if len(falling) < MIN_EXTRAPOLATED_TICKS or falling[-1][0] < MIN_EXTRAPOLATED_SHARE * distance:
        return None
    a, b, c = np.polyfit([p[0] for p in falling], [p[1] for p in falling], 2)
    return eye[2] - float(a * distance**2 + b * distance + c), True


def _velocities(ticks: list[_Point]) -> list[tuple[float, float, float]]:
    """The velocity between each two ticks, from their positions; the velocity a round logs can be stale."""
    ordered = sorted(ticks, key=lambda p: p.t)
    return [
        ((b.x - a.x) / (b.t - a.t), (b.y - a.y) / (b.t - a.t), (b.z - a.z) / (b.t - a.t))
        for a, b in pairwise(ordered)
        if b.t > a.t
    ]


def _bounced(ticks: list[_Point]) -> bool:
    """Whether the round turned back or lost half its speed between two ticks, by the velocity its positions
    give (the plugin's own rule, applied to positions)."""
    speeds = _velocities(ticks)
    for before, after in pairwise(speeds):
        length = math.hypot(*before)
        if length >= BOUNCE_SPEED and (
            sum(x * y for x, y in zip(before, after, strict=True)) < 0.0 or math.hypot(*after) < length * BOUNCE_SHARE
        ):
            return True
    return False


@dataclass
class Launcher:
    """The launcher lines read so far: the ticks and events of each shot until its shot line, then the shots."""

    pending: dict[tuple[str, ...], _Pending] = field(default_factory=dict)
    shots: list[_Shot] = field(default_factory=list)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        weapon = fields["weapon"]
        if not weapon:
            raise LauncherError("weapon is empty")
        try_kind = _one_of(fields, "try", TRIES)
        distance = _count(fields, "distance", int(MAX_COORD))
        if distance == 0:
            raise LauncherError("distance must be above 0")
        _count(fields, "shot", MAX_SHOTS)
        key = tuple(fields[k] for k in _SHOT[1:])
        pending = self.pending.setdefault(key, _Pending())
        if kind == TICK_KIND:
            if len(pending.ticks) >= MAX_TICKS:
                raise LauncherError(f"a shot has more than {MAX_TICKS} ticks")
            pending.ticks.append(_point(fields))
            return
        if kind == EVENT_KIND:
            event = _one_of(fields, "event", EVENTS)
            victim = _one_of(fields, "victim", VICTIMS)
            damage = _count(fields, "damage", MAX_DAMAGE)
            if (victim != "none") != (event == "hurt") or (event != "hurt" and damage != 0):
                raise LauncherError(f"only a hurt event names a victim and damage: {event} with {victim}, {damage}")
            if len(pending.events) >= MAX_TICKS:
                raise LauncherError(f"a shot has more than {MAX_TICKS} events")
            pending.events.append((event, _point(fields)))
            return
        self._shot(try_kind, distance, fields, self.pending.pop(key))

    def _shot(self, kind: str, distance: int, fields: Mapping[str, str], pending: _Pending) -> None:
        _one_of(fields, "stance", STANCES)
        outcome = _one_of(fields, "outcome", OUTCOMES)
        if fields["bounced"] not in ("0", "1"):
            raise LauncherError(f"bounced must be 0 or 1: {fields['bounced']!r}")
        round_name = fields["round"]
        if (round_name == "none") != (outcome == "none"):
            raise LauncherError(f"a shot names its round exactly when one appeared: {round_name} with {outcome}")
        eye = tuple(_number(fields, key, -MAX_COORD, MAX_COORD) for key in ("eye_x", "eye_y", "eye_z"))
        eye3 = (eye[0], eye[1], eye[2])
        pitch = _number(fields, "pitch", -90.0, 90.0)
        yaw = _number(fields, "yaw", -360.0, 360.0)
        view = _forward(pitch, yaw)
        # The first event of each name: reversed, so the first one is written last.
        events = dict(reversed(pending.events))
        spawn = events.get("spawn")
        end = events.get("detonate") or events.get("removed") or events.get("live")
        detonate = events.get("detonate")
        finish = detonate or events.get("removed")
        impact_yaw = None
        if end is not None:
            across = (end.x - eye3[0], end.y - eye3[1], 0.0)
            impact_yaw = _angle((view[0], view[1], 0.0), across)
        drop = _drop(eye3, pending.ticks, distance) if kind == "flight" else None
        self.shots.append(
            _Shot(
                weapon=fields["weapon"],
                kind=kind,
                distance=distance,
                round=round_name,
                outcome=outcome,
                bounced=fields["bounced"] == "1" or _bounced(pending.ticks),
                damage=_count(fields, "damage", MAX_DAMAGE),
                self_damage=_count(fields, "self_damage", MAX_DAMAGE),
                speed=_number(fields, "speed", 0.0, MAX_SPEED),
                launch_speed=math.hypot(spawn.vx, spawn.vy, spawn.vz) if spawn else None,
                launch_angle=_angle(view, (spawn.vx, spawn.vy, spawn.vz)) if spawn else None,
                impact_yaw=impact_yaw,
                drop=drop[0] if drop else None,
                drop_extrapolated=bool(drop and drop[1]),
                detonate_distance=math.hypot(detonate.x - eye3[0], detonate.y - eye3[1]) if detonate else None,
                flight_seconds=finish.t if finish else None,
            )
        )

    def _grouped(self, spread: bool) -> list[tuple[tuple[str, str, int], list[_Shot]]]:
        groups: dict[tuple[str, str, int], list[_Shot]] = {}
        for shot in self.shots:
            if (shot.kind in SPREAD_TRIES) == spread:
                groups.setdefault((shot.weapon, shot.kind, shot.distance), []).append(shot)
        return sorted(groups.items())

    def rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for (weapon, kind, distance), shots in self._grouped(spread=False):
            outcomes = [s.outcome for s in shots]
            rows.append(
                {
                    "weapon": weapon,
                    "try": kind,
                    "distance": distance,
                    "rounds": sorted({s.round for s in shots if s.round != "none"}),
                    "shots": len(shots),
                    **{outcome: outcomes.count(outcome) for outcome in OUTCOMES},
                    "bounced": sum(s.bounced for s in shots),
                    "damage": median([s.damage for s in shots]),
                    "self_damage": median([s.self_damage for s in shots]),
                    "launch_speed": median([s.launch_speed for s in shots if s.launch_speed is not None]),
                    "drop": median([s.drop for s in shots if s.drop is not None]),
                    "drop_extrapolated": sum(s.drop_extrapolated for s in shots),
                    "detonate_distance": median(
                        [s.detonate_distance for s in shots if s.detonate_distance is not None]
                    ),
                    "flight_seconds": median([s.flight_seconds for s in shots if s.flight_seconds is not None]),
                }
            )
        return rows

    def spread_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for (weapon, kind, distance), shots in self._grouped(spread=True):
            angles = [s.launch_angle for s in shots if s.launch_angle is not None]
            impacts = [s.impact_yaw for s in shots if s.impact_yaw is not None]
            rows.append(
                {
                    "weapon": weapon,
                    "try": kind,
                    "distance": distance,
                    "shots": len(shots),
                    "rounds": sum(s.outcome != "none" for s in shots),
                    "speed": median([s.speed for s in shots]),
                    "launch_angle": median(angles),
                    "largest_launch_angle": max(angles) if angles else None,
                    "impact_yaw": median(impacts),
                    "largest_impact_yaw": max(impacts) if impacts else None,
                }
            )
        return rows
