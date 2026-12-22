"""Reading the ``aim_range`` log lines: how wide the engine's aim check spreads the bullets.

For each bullet of the range test the plugin logs one ``mapgen_puppet aim_range`` line
(``docs/dev/puppet-protocol.md``, "Aim range line"): the ``weapon``, the ``distance`` to the struck
point, ``drawn=YAW,PITCH`` (the aim offset the engine check asked for, in degrees), the struck position
``pos``, the puppet's ``eye`` and ``view=PITCH,YAW``. Right before it, an ``aim_range_mode`` line gives
the puppet's ``stance`` (stand, crouch or prone), its horizontal ``speed`` (units per second) and
whether its iron ``sights`` were up (1) or not (0), all three read at the trigger press. The mode has a
line of its own so that a reader which knows only the ``aim_range`` line still reads the shots. After
it, an ``aim_range_tick`` line gives the server ticks of the trigger press (``fire_tick``) and of the
strike (``tick``): the same delay at every distance means the bullet is hitscan.
Between the ``aim_range`` line and its ``aim_range_tick`` line, an ``aim_range_fire`` line gives the
``eye`` the plugin read at the trigger press, before the command moved the puppet. The ``eye`` of the
``aim_range`` line is read at the strike, after the move. A moving puppet's bullet leaves as from one
more step on: from the strike eye plus the step from the fire eye to it. The operator's strafing runs
show it: from that point the spread is the same angle from 250 to 3000 units, while from the fire eye or
the strike eye a part of it falls as one over the distance. (The same line follows if the engine fires
from the strike eye along the view the plugin set one command before.) So a shot with an
``aim_range_fire`` line takes its angle from that point, and a shot of an older plugin without one
from its own ``eye``. A still puppet has one eye for all three. The fire eye has a line of its own,
after the shot, so that a reader which does not know it still reads the shots.
A try that holds the puppet at a suppression level logs an ``aim_range_level`` line with the ``level``
(0 to 100) before the ``aim_range_mode`` line of each shot; the shot is then in that level's group, and
the group has ``suppression_level``. A shot without one is held at no level, and its group has no
``suppression_level``. The level has a line of its own, before the mode line, so that a reader which does
not know it skips it and still reads the shot.
This module groups the lines by weapon, distance, stance, speed band (``SPEED_BAND`` units per second
wide, from 0) and sights. Per group and per axis it gives the standard deviation of the measured angle
(the bullet direction from the point it left from, less the view) and of the measured angle less the drawn offset,
with the shot count. The standard deviation is the population one, so a group of one shot has 0. The trigger-to-strike
delay of the ``aim_range_tick`` lines is given for each weapon and distance, so every group of a
weapon and distance carries the same ``delay_ticks``.

Angles follow the Source engine (``mapgen.build.aim``). The log is untrusted input: a malformed
``aim_range``, ``aim_range_mode`` or ``aim_range_tick`` line, or an ``aim_range`` line without an
``aim_range_mode`` line right before it, or an ``aim_range_fire`` line without an ``aim_range`` line
right before it, or a malformed ``aim_range_level`` line, stops the read with ``AimRangeError`` naming the line; other
lines are ignored. The
output is sorted and rounded, so the same log gives the same bytes.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from mapgen.analyze.output import dumps
from mapgen.build.aim import MIN_DISTANCE, _bullet_angles, _wrap

SCHEMA_VERSION = 3
DECIMALS = 3
# How far a logged offset may be from the planned one, in degrees: the offsets file rounds to 3 decimals and the
# plugin's log cuts off after 3.
OFFSET_TOLERANCE = 0.003
MAX_LINE = 512
MAX_DISTANCE = 100000.0
# The width of a speed band in units per second: a band holds the speeds from a multiple of it up to,
# not including, the next. Still, walking and running then fall in different bands.
SPEED_BAND = 25.0
MAX_SPEED = 2000.0
STANCES = ("stand", "crouch", "prone")

_LINE = re.compile(r"mapgen_puppet aim_range (?P<rest>.*)$")
_PAIR = re.compile(r"^(?P<key>[a-z_]{1,16})=(?P<value>[A-Za-z0-9_.,\-]{1,96})$")
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_FIELDS = {"uid", "weapon", "distance", "drawn", "pos", "eye", "view", "t"}
_MODE_LINE = re.compile(r"mapgen_puppet aim_range_mode (?P<rest>.*)$")
_MODE_FIELDS = {"stance", "speed", "sights"}
_TICK_LINE = re.compile(r"mapgen_puppet aim_range_tick (?P<rest>.*)$")
_TICK_FIELDS = {"weapon", "distance", "fire_tick", "tick"}
_FIRE_LINE = re.compile(r"mapgen_puppet aim_range_fire (?P<rest>.*)$")
_FIRE_FIELDS = {"eye"}
_LEVEL_LINE = re.compile(r"mapgen_puppet aim_range_level (?P<rest>.*)$")
_LEVEL_FIELDS = {"level"}
MAX_LEVEL = 100.0


class AimRangeError(ValueError):
    """An ``aim_range`` line the reader cannot trust."""


def _numbers(text: str, count: int, key: str) -> tuple[float, ...]:
    parts = text.split(",")
    if len(parts) != count:
        raise AimRangeError(f"{key}={text!r} does not have {count} numbers")
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise AimRangeError(f"{key}={text!r} is not numbers") from exc
    if not all(math.isfinite(value) for value in values):
        raise AimRangeError(f"{key}={text!r} is not finite")
    return values


class _Shot(NamedTuple):
    weapon: str
    distance: float
    stance: str
    band: float
    sights: bool
    level: float | None
    drawn: tuple[float, float]
    yaw: float
    pitch: float
    pos: tuple[float, ...]
    view: tuple[float, float]
    eye: tuple[float, ...]

    def from_eye(self, eye: tuple[float, ...]) -> _Shot:
        """The shot with its angle taken from ``eye`` instead of the eye of its line."""
        pitch, yaw = _bullet_angles(eye, self.pos)
        return self._replace(yaw=_wrap(yaw - self.view[1]), pitch=pitch - self.view[0])

    def fired_at(self, fire_eye: tuple[float, ...]) -> _Shot:
        """The shot with its angle taken from where its bullet left: the strike eye, one more step on
        from ``fire_eye``, the eye at the trigger press."""
        return self.from_eye(tuple(2.0 * s - f for s, f in zip(self.eye, fire_eye, strict=True)))


def speed_band(speed: float) -> float:
    """The lower end of the speed band that holds ``speed``."""
    return math.floor(speed / SPEED_BAND) * SPEED_BAND + 0.0


class _Mode(NamedTuple):
    stance: str
    band: float
    sights: bool
    level: float | None = None


def _fields(text: str, line: re.Pattern[str], name: str, wanted: set[str]) -> dict[str, str] | None:
    """The fields of a ``name`` line, which must be exactly ``wanted``, or None for another line."""
    if len(text) > MAX_LINE:
        raise AimRangeError(f"{name} line too long")
    match = line.search(text)
    if match is None:
        return None
    fields: dict[str, str] = {}
    for token in match.group("rest").split():
        pair = _PAIR.match(token)
        if pair is None:
            raise AimRangeError(f"malformed field {token[:40]!r}")
        fields[pair.group("key")] = pair.group("value")
    if set(fields) != wanted:
        raise AimRangeError(f"{name} line has fields {sorted(fields)}, wants {sorted(wanted)}")
    return fields


def _parse_mode(text: str) -> _Mode | None:
    """The stance, speed band and sights of an ``aim_range_mode`` line, or None for another line."""
    fields = _fields(text, _MODE_LINE, "aim_range_mode", _MODE_FIELDS)
    if fields is None:
        return None
    if fields["stance"] not in STANCES:
        raise AimRangeError(f"stance {fields['stance'][:20]!r} is not one of {', '.join(STANCES)}")
    (speed,) = _numbers(fields["speed"], 1, "speed")
    if not 0.0 <= speed <= MAX_SPEED:
        raise AimRangeError(f"speed {speed} is outside 0..{MAX_SPEED}")
    if fields["sights"] not in ("0", "1"):
        raise AimRangeError(f"sights={fields['sights'][:20]!r} is not 0 or 1")
    return _Mode(fields["stance"], speed_band(speed), fields["sights"] == "1")


def _parse(text: str, mode: _Mode | None) -> _Shot | None:
    """The shot of an ``aim_range`` line, in the ``mode`` of the line before it, or None for another line."""
    fields = _fields(text, _LINE, "aim_range", _FIELDS)
    if fields is None:
        return None
    if mode is None:
        raise AimRangeError("aim_range line without an aim_range_mode line before it")
    weapon = fields["weapon"]
    if _NAME.match(weapon) is None:
        raise AimRangeError(f"weapon {weapon[:40]!r} is not a classname")
    (distance,) = _numbers(fields["distance"], 1, "distance")
    if not MIN_DISTANCE <= distance <= MAX_DISTANCE:
        raise AimRangeError(f"distance {distance} is outside {MIN_DISTANCE}..{MAX_DISTANCE}")
    drawn_yaw, drawn_pitch = _numbers(fields["drawn"], 2, "drawn")
    view_pitch, view_yaw = _numbers(fields["view"], 2, "view")
    if not -90.0 <= view_pitch <= 90.0:
        raise AimRangeError(f"view pitch {view_pitch} is outside -90..90")
    pos = _numbers(fields["pos"], 3, "pos")
    shot = _Shot(
        weapon,
        round(distance, 2) + 0.0,
        mode.stance,
        mode.band,
        mode.sights,
        mode.level,
        (drawn_yaw, drawn_pitch),
        0.0,
        0.0,
        pos,
        (view_pitch, view_yaw),
        _numbers(fields["eye"], 3, "eye"),
    )
    return shot.from_eye(shot.eye)


def _parse_level(text: str) -> float | None:
    """The suppression level of an ``aim_range_level`` line, or None for another line."""
    fields = _fields(text, _LEVEL_LINE, "aim_range_level", _LEVEL_FIELDS)
    if fields is None:
        return None
    (level,) = _numbers(fields["level"], 1, "level")
    if not 0.0 <= level <= MAX_LEVEL:
        raise AimRangeError(f"level {level} is outside 0..{MAX_LEVEL}")
    return round(level, 2) + 0.0


def _parse_fire(text: str) -> tuple[float, ...] | None:
    """The eye of an ``aim_range_fire`` line, or None for another line."""
    fields = _fields(text, _FIRE_LINE, "aim_range_fire", _FIRE_FIELDS)
    if fields is None:
        return None
    return _numbers(fields["eye"], 3, "eye")


def _parse_tick(text: str) -> tuple[str, float, int] | None:
    """The (weapon, distance, ticks from trigger to strike) of an ``aim_range_tick`` line, or None."""
    fields = _fields(text, _TICK_LINE, "aim_range_tick", _TICK_FIELDS)
    if fields is None:
        return None
    if _NAME.match(fields["weapon"]) is None:
        raise AimRangeError(f"weapon {fields['weapon'][:40]!r} is not a classname")
    ticks = []
    for key in ("fire_tick", "tick"):
        if not fields[key].isdecimal():
            raise AimRangeError(f"{key}={fields[key][:20]!r} is not a tick count")
        ticks.append(int(fields[key]))
    if ticks[1] < ticks[0]:
        raise AimRangeError("the strike tick is before the trigger tick")
    (distance,) = _numbers(fields["distance"], 1, "distance")
    return fields["weapon"], round(distance, 2) + 0.0, ticks[1] - ticks[0]


def _axis(measured: list[float], drawn: list[float]) -> dict[str, float]:
    residual = [m - d for m, d in zip(measured, drawn, strict=True)]
    return {
        "measured_std": round(statistics.pstdev(measured), DECIMALS) + 0.0,
        "residual_std": round(statistics.pstdev(residual), DECIMALS) + 0.0,
    }


def _planned_of(shots: list[_Shot], planned: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The planned offsets of the shots that struck, or all of them when a shot's offset is not a planned one.

    A wide offset can miss the wall and leave no line, so the shots that struck are narrower than the plan."""
    own = [
        min(planned, key=lambda p: math.hypot(p[0] - shot.drawn[0], p[1] - shot.drawn[1]), default=shot.drawn)
        for shot in shots
    ]
    near = all(math.dist(offset, shot.drawn) <= OFFSET_TOLERANCE for offset, shot in zip(own, shots, strict=True))
    return own if near else list(planned)


def _axes(shots: list[_Shot], planned: Sequence[tuple[float, float]] | None) -> dict[str, dict[str, float]]:
    axes = {
        "yaw": _axis([s.yaw for s in shots], [s.drawn[0] for s in shots]),
        "pitch": _axis([s.pitch for s in shots], [s.drawn[1] for s in shots]),
    }
    if planned is not None:
        for values, offsets in zip(axes.values(), zip(*_planned_of(shots, planned), strict=True), strict=True):
            values["aim_std"] = round(statistics.pstdev(offsets), DECIMALS) + 0.0
    return axes


def read_aim_range(
    lines: Iterable[str], planned: Mapping[float, Sequence[tuple[float, float]]] | None = None
) -> dict[str, object]:
    """The aim-range document: per weapon, distance, stance, speed band, sights and held suppression level,
    the deviation of each axis and the shot count.

    With the ``planned`` (yaw, pitch) offsets of each distance, each axis of a planned distance also has
    ``aim_std``: the deviation of the planned offsets of the shots that struck."""
    groups: dict[tuple[str, float, int, float, bool, float], list[_Shot]] = {}
    delays: dict[tuple[str, float], list[int]] = {}
    mode: _Mode | None = None
    # The level of the aim_range_level line before, which the next aim_range_mode line takes.
    held: float | None = None
    # The group and the shot of the aim_range line right before, which an aim_range_fire line takes.
    last: list[_Shot] | None = None
    for number, text in enumerate(lines, start=1):
        line = text.rstrip("\n")
        try:
            # Each aim_range line takes the mode of the aim_range_mode line right before it.
            parsed = _parse(line, mode)
            mode = None if parsed is not None else _parse_mode(line)
            if mode is not None:
                mode, held = mode._replace(level=held), None
            level = _parse_level(line) if parsed is None and mode is None else None
            if level is not None:
                held = level
            fire = _parse_fire(line) if parsed is None and mode is None and level is None else None
            if fire is not None:
                if last is None:
                    raise AimRangeError("aim_range_fire line without an aim_range line right before it")
                last[-1] = last[-1].fired_at(fire)
            tick = _parse_tick(line) if parsed is None and mode is None and level is None and fire is None else None
        except AimRangeError as exc:
            raise AimRangeError(f"line {number}: {exc}") from exc
        last = None
        if tick is not None:
            delays.setdefault((tick[0], tick[1]), []).append(tick[2])
        if parsed is None:
            continue
        # A shot held at no level sorts before the held levels.
        held_key = -1.0 if parsed.level is None else parsed.level
        key = (parsed.weapon, parsed.distance, STANCES.index(parsed.stance), parsed.band, parsed.sights, held_key)
        last = groups.setdefault(key, [])
        last.append(parsed)
    entries: list[dict[str, object]] = []
    for (weapon, distance, stance, band, sights, held_key), shots in sorted(groups.items()):
        entry: dict[str, object] = {
            "weapon": weapon,
            "distance": distance,
            "stance": STANCES[stance],
            "speed_band": {"min": band, "max": band + SPEED_BAND},
            "sights": sights,
            "shots": len(shots),
            **_axes(shots, None if planned is None else planned.get(distance)),
        }
        if held_key >= 0.0:
            entry["suppression_level"] = held_key
        if (weapon, distance) in delays:
            ticks = delays[(weapon, distance)]
            entry["delay_ticks"] = {"min": min(ticks), "max": max(ticks)}
        entries.append(entry)
    return {"schema_version": SCHEMA_VERSION, "groups": entries}


def to_json(document: dict[str, object]) -> str:
    return dumps(document).decode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Spread of the measured aim by weapon, distance, stance, speed and sights."
    )
    parser.add_argument("log", type=Path, help="the game log with the mapgen_puppet aim_range lines")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = read_aim_range(args.log.read_text(encoding="utf-8").splitlines())
    except (OSError, ValueError) as exc:
        print(f"aim_range: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(to_json(document), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
