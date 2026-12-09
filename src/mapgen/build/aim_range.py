"""Reading the ``aim_range`` log lines: how wide the engine's aim check spreads the bullets.

For each bullet of the range test the plugin logs one ``mapgen_puppet aim_range`` line
(``docs/dev/puppet-protocol.md``, "Aim range line"): the ``weapon``, the ``distance`` to the struck
point, ``drawn=YAW,PITCH`` (the aim offset the engine check asked for, in degrees), the struck position
``pos``, the puppet's ``eye`` and ``view=PITCH,YAW``, and the server ticks of the trigger press
(``fire_tick``) and of the strike (``tick``): the same delay at every distance means the bullet is
hitscan. This module groups the lines by weapon and distance. Per group and per axis it gives the
standard deviation of the measured angle (the bullet direction from
the eye, less the view) and of the measured angle less the drawn offset, with the shot
count. The standard deviation is the population one, so a group of one shot has 0.

Angles follow the Source engine (``mapgen.build.aim``). The log is untrusted input: a malformed
``aim_range`` line stops the read with ``AimRangeError`` naming the line; other lines are ignored. The
output is sorted and rounded, so the same log gives the same bytes.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path

from mapgen.analyze.output import dumps
from mapgen.build.aim import MIN_DISTANCE, _bullet_angles, _wrap

SCHEMA_VERSION = 2
DECIMALS = 3
MAX_LINE = 512
MAX_DISTANCE = 100000.0

_LINE = re.compile(r"mapgen_puppet aim_range (?P<rest>.*)$")
_PAIR = re.compile(r"^(?P<key>[a-z_]{1,16})=(?P<value>[A-Za-z0-9_.,\-]{1,96})$")
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_FIELDS = {"uid", "weapon", "distance", "drawn", "pos", "eye", "view", "t"}
_TICK_LINE = re.compile(r"mapgen_puppet aim_range_tick (?P<rest>.*)$")
_TICK_FIELDS = {"weapon", "distance", "fire_tick", "tick"}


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


def _parse(text: str) -> tuple[str, float, tuple[float, float], float, float] | None:
    """The (weapon, distance, drawn, yaw error, pitch error) of an ``aim_range`` line, or None."""
    if len(text) > MAX_LINE:
        raise AimRangeError("aim_range line too long")
    match = _LINE.search(text)
    if match is None:
        return None
    fields: dict[str, str] = {}
    for token in match.group("rest").split():
        pair = _PAIR.match(token)
        if pair is None:
            raise AimRangeError(f"malformed field {token[:40]!r}")
        fields[pair.group("key")] = pair.group("value")
    if set(fields) != _FIELDS:
        raise AimRangeError(f"aim_range line has fields {sorted(fields)}, wants {sorted(_FIELDS)}")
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
    bullet_pitch, bullet_yaw = _bullet_angles(_numbers(fields["eye"], 3, "eye"), _numbers(fields["pos"], 3, "pos"))
    return weapon, distance, (drawn_yaw, drawn_pitch), _wrap(bullet_yaw - view_yaw), bullet_pitch - view_pitch


def _parse_tick(text: str) -> tuple[str, float, int] | None:
    """The (weapon, distance, ticks from trigger to strike) of an ``aim_range_tick`` line, or None."""
    if len(text) > MAX_LINE:
        raise AimRangeError("aim_range_tick line too long")
    match = _TICK_LINE.search(text)
    if match is None:
        return None
    fields: dict[str, str] = {}
    for token in match.group("rest").split():
        pair = _PAIR.match(token)
        if pair is None:
            raise AimRangeError(f"malformed field {token[:40]!r}")
        fields[pair.group("key")] = pair.group("value")
    if set(fields) != _TICK_FIELDS:
        raise AimRangeError(f"aim_range_tick line has fields {sorted(fields)}, wants {sorted(_TICK_FIELDS)}")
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


def read_aim_range(lines: Iterable[str]) -> dict[str, object]:
    """The aim-range document: per weapon and distance, the deviation of each axis and the shot count."""
    groups: dict[tuple[str, float], list[tuple[float, float, float, float]]] = {}
    delays: dict[tuple[str, float], list[int]] = {}
    for number, text in enumerate(lines, start=1):
        try:
            parsed = _parse(text.rstrip("\n"))
        except AimRangeError as exc:
            raise AimRangeError(f"line {number}: {exc}") from exc
        if parsed is None:
            try:
                tick = _parse_tick(text.rstrip("\n"))
            except AimRangeError as exc:
                raise AimRangeError(f"line {number}: {exc}") from exc
            if tick is not None:
                delays.setdefault((tick[0], tick[1]), []).append(tick[2])
            continue
        weapon, distance, drawn, yaw, pitch = parsed
        groups.setdefault((weapon, round(distance, 2) + 0.0), []).append((yaw, pitch, drawn[0], drawn[1]))
    entries: list[dict[str, object]] = []
    for (weapon, distance), shots in sorted(groups.items()):
        entry: dict[str, object] = {
            "weapon": weapon,
            "distance": distance,
            "shots": len(shots),
            "yaw": _axis([s[0] for s in shots], [s[2] for s in shots]),
            "pitch": _axis([s[1] for s in shots], [s[3] for s in shots]),
        }
        if (weapon, distance) in delays:
            ticks = delays[(weapon, distance)]
            entry["delay_ticks"] = {"min": min(ticks), "max": max(ticks)}
        entries.append(entry)
    return {"schema_version": SCHEMA_VERSION, "groups": entries}


def to_json(document: dict[str, object]) -> str:
    return dumps(document).decode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Spread of the measured aim by weapon and distance.")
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
