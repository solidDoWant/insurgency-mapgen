"""Reading the aim test: does each bullet fly where the puppet looks?

In a wall test (``mapgen_puppet_measure_wall``) the measurement puppet holds fixed views and fires at the
walls of ``fixture_measure``. The plugin logs one ``mapgen_puppet bullet_impact`` line for each bullet
trace (``docs/dev/puppet-protocol.md``, "Bullet lines"): its unit direction ``dir`` and the puppet's view
``view=PITCH,YAW`` in the same tick. This module groups those lines by weapon and view and gives, for
each group, the median angle from the view to the bullet, in yaw and in pitch. A group passes when both
medians are at most ``TOLERANCE_DEGREES`` from zero. The median keeps one stray shotgun pellet or one
spread-wide round from failing a group.

Angles follow the Source engine: yaw turns from +x towards +y, and a positive pitch looks down, so a
direction ``(dx, dy, dz)`` has yaw ``atan2(dy, dx)`` and pitch ``-asin(dz)``. A yaw error is wrapped to
-180..180 degrees, and a view's yaw is reported in 0..360, so ``-90`` and ``270`` are the same view.

The log is untrusted input: a malformed ``bullet_impact`` line stops the read with ``AimError``; other
lines are ignored. The output is sorted and rounded, so the same log gives the same bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

SCHEMA_VERSION = 1
TOLERANCE_DEGREES = 2.0
# Errors are rounded to this many decimals before the pass rule reads them, so a bullet exactly on the
# tolerance passes whatever the last bits of the logged direction are.
DECIMALS = 3
MAX_LINE = 512

_LINE = re.compile(r"mapgen_puppet bullet_impact (?P<rest>.*)$")
_PAIR = re.compile(r"^(?P<key>[a-z_]{1,16})=(?P<value>[A-Za-z0-9_.,\-]{1,96})$")
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_FIELDS = {"uid", "weapon", "start", "dir", "end", "eye", "view", "t"}


class AimError(ValueError):
    """A ``bullet_impact`` line the reader cannot trust."""


def _numbers(text: str, count: int, key: str) -> tuple[float, ...]:
    parts = text.split(",")
    if len(parts) != count:
        raise AimError(f"{key}={text!r} does not have {count} numbers")
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise AimError(f"{key}={text!r} is not numbers") from exc
    if not all(math.isfinite(value) for value in values):
        raise AimError(f"{key}={text!r} is not finite")
    return values


def _fields(text: str) -> dict[str, str] | None:
    if len(text) > MAX_LINE:
        raise AimError("bullet_impact line too long")
    match = _LINE.search(text)
    if match is None:
        return None
    fields: dict[str, str] = {}
    for token in match.group("rest").split():
        pair = _PAIR.match(token)
        if pair is None:
            raise AimError(f"malformed field {token[:40]!r}")
        fields[pair.group("key")] = pair.group("value")
    if set(fields) != _FIELDS:
        raise AimError(f"bullet_impact line has fields {sorted(fields)}, wants {sorted(_FIELDS)}")
    return fields


def _wrap(degrees: float) -> float:
    """``degrees`` in -180..180."""
    return (degrees + 180.0) % 360.0 - 180.0


def _bullet_angles(direction: tuple[float, ...]) -> tuple[float, float]:
    """The (pitch, yaw) of a direction, in Source's convention."""
    length = math.sqrt(sum(c * c for c in direction))
    if not 0.5 < length < 1.5:
        raise AimError(f"dir has length {length:.3f}, not a unit vector")
    dx, dy, dz = (c / length for c in direction)
    return -math.degrees(math.asin(max(-1.0, min(1.0, dz)))), math.degrees(math.atan2(dy, dx))


def read_aim(lines: Iterable[str]) -> dict[str, object]:
    """The aim document of the lines: per weapon and view, the median bullet error and whether it passes."""
    groups: dict[tuple[str, float, float], tuple[list[float], list[float]]] = {}
    for text in lines:
        fields = _fields(text.rstrip("\n"))
        if fields is None:
            continue
        weapon = fields["weapon"]
        if _NAME.match(weapon) is None:
            raise AimError(f"weapon {weapon[:40]!r} is not a classname")
        view_pitch, view_yaw = _numbers(fields["view"], 2, "view")
        if not -90.0 <= view_pitch <= 90.0:
            raise AimError(f"view pitch {view_pitch} is outside -90..90")
        bullet_pitch, bullet_yaw = _bullet_angles(_numbers(fields["dir"], 3, "dir"))
        key = (weapon, round(view_pitch, 2) + 0.0, round(view_yaw % 360.0, 2) % 360.0 + 0.0)
        yaw_errors, pitch_errors = groups.setdefault(key, ([], []))
        yaw_errors.append(_wrap(bullet_yaw - view_yaw))
        pitch_errors.append(bullet_pitch - view_pitch)
    views: list[dict[str, object]] = []
    for (weapon, pitch, yaw), (yaw_errors, pitch_errors) in sorted(groups.items()):
        yaw_error = round(statistics.median(yaw_errors), DECIMALS) + 0.0
        pitch_error = round(statistics.median(pitch_errors), DECIMALS) + 0.0
        views.append(
            {
                "weapon": weapon,
                "view_pitch": pitch,
                "view_yaw": yaw,
                "impacts": len(yaw_errors),
                "yaw_error": yaw_error,
                "pitch_error": pitch_error,
                "pass": abs(yaw_error) <= TOLERANCE_DEGREES and abs(pitch_error) <= TOLERANCE_DEGREES,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "tolerance_degrees": TOLERANCE_DEGREES,
        "views": views,
        "pass": bool(views) and all(entry["pass"] for entry in views),
    }


def to_json(document: Mapping[str, object]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare each bullet's direction with the puppet's view.")
    parser.add_argument("log", type=Path, help="the game log with the mapgen_puppet bullet_impact lines")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = read_aim(args.log.read_text(encoding="utf-8").splitlines())
    except (OSError, ValueError) as exc:
        print(f"aim: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(to_json(document), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
