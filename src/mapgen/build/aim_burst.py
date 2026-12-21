"""Reading the burst test's log lines: how far a held trigger spreads the bullets, against single shots.

In the burst run the plugin holds fire at each wall for ``BURST_SHOTS`` rounds, with a command seed of
its own for each round, and repeats the burst in many tries. Each impact gives the ``aim_range`` lines of
``mapgen.build.aim_range`` (the mode, the shot, the fire eye and the tick), and right before the mode line
one ``mapgen_puppet aim_burst weapon=W distance=D shot=N tick=K`` line (``docs/dev/puppet-protocol.md``,
"Burst line"): ``N`` counts the rounds of the burst from 1. A reader of the ``aim_range`` lines skips
the burst line.

An ``aim_range`` shot with no burst line before it is a single shot of the aim-range run (0.5 s apart).
Only the default mode counts for the comparison: standing, still, hip fire, no held level. So the log of
the burst run and the log of the aim-range run can be read together, one after the other.

Per weapon and distance the document holds these sets of impacts: ``single``, ``burst_1`` (round 1),
``burst_1_3`` (rounds 1 to 3) and ``burst_1_10`` (rounds 1 to 10). Each set has its ``shots`` and two
angles in degrees, both from the view toward the centre of the wall, less the offset the engine check
drew (a burst draws none): ``rms`` is the root mean square of the angle, and ``radius`` is the largest
angle, the radius around the view that holds every impact of the set. A set with no shots is left out.

The log is untrusted input: a malformed line, an ``aim_burst`` line that is not followed by its mode and
``aim_range`` lines, or a round number outside 1 to ``BURST_SHOTS``, stops the read with ``AimRangeError``
naming the line. The output is sorted and rounded, so the same log gives the same bytes.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from mapgen.analyze.output import dumps
from mapgen.build.aim_range import (
    _NAME,
    STANCES,
    AimRangeError,
    _fields,
    _Mode,
    _numbers,
    _parse,
    _parse_fire,
    _parse_level,
    _parse_mode,
    _Shot,
)

SCHEMA_VERSION = 1
DECIMALS = 3
BURST_SHOTS = 10
# The sets of impacts of a weapon and distance: name, and the rounds of a burst it holds (None: single shots).
SETS: tuple[tuple[str, int | None], ...] = (("single", None), ("burst_1", 1), ("burst_1_3", 3), ("burst_1_10", 10))

# Standing, still, hip fire, no held level: the mode a burst fires in.
_MODE_DEFAULT = _Mode(STANCES[0], 0.0, False, None)
_BURST_LINE = re.compile(r"mapgen_puppet aim_burst (?P<rest>.*)$")
_BURST_FIELDS = {"weapon", "distance", "shot", "tick"}


def _parse_burst(text: str) -> tuple[str, float, int] | None:
    """The (weapon, distance, round number) of an ``aim_burst`` line, or None for another line."""
    fields = _fields(text, _BURST_LINE, "aim_burst", _BURST_FIELDS)
    if fields is None:
        return None
    if _NAME.match(fields["weapon"]) is None:
        raise AimRangeError(f"weapon {fields['weapon'][:40]!r} is not a classname")
    (distance,) = _numbers(fields["distance"], 1, "distance")
    if not fields["shot"].isdecimal() or not 1 <= int(fields["shot"]) <= BURST_SHOTS:
        raise AimRangeError(f"shot={fields['shot'][:20]!r} is not a round from 1 to {BURST_SHOTS}")
    if not fields["tick"].isdecimal():
        raise AimRangeError(f"tick={fields['tick'][:20]!r} is not a tick count")
    return fields["weapon"], round(distance, 2) + 0.0, int(fields["shot"])


def _angle(shot: _Shot) -> float:
    """The angle of the impact from the view, less the drawn offset, in degrees."""
    return math.hypot(shot.yaw - shot.drawn[0], shot.pitch - shot.drawn[1])


class _Impact(NamedTuple):
    """One impact: its burst round (None for a single shot), the shot and the mode it was fired in."""

    round_number: int | None
    shot: _Shot
    mode: _Mode


def _impacts(lines: Iterable[str]) -> list[_Impact]:
    """The impacts of the log lines, each with the burst line, mode line and fire line that belong to it."""
    impacts: list[_Impact] = []
    mode: _Mode | None = None
    # The burst line before the next aim_range line: (weapon, distance, round, line number).
    burst: tuple[str, float, int, int] | None = None
    held: float | None = None
    after_shot = False
    for number, text in enumerate(lines, start=1):
        line = text.rstrip("\n")
        try:
            shot = _parse(line, mode)
            if shot is not None:
                if burst is not None and burst[:2] != (shot.weapon, shot.distance):
                    raise AimRangeError("aim_burst line and aim_range line differ in weapon or distance")
                impacts.append(_Impact(None if burst is None else burst[2], shot, mode or _MODE_DEFAULT))
                burst, mode = None, None
            elif (fire := _parse_fire(line)) is not None:
                if not after_shot:
                    raise AimRangeError("aim_range_fire line without an aim_range line right before it")
                impacts[-1] = impacts[-1]._replace(shot=impacts[-1].shot.fired_at(fire))
            elif (found := _parse_burst(line)) is not None:
                if burst is not None:
                    raise AimRangeError(f"aim_burst line {burst[3]} has no aim_range line")
                burst = (*found, number)
            elif (read := _parse_mode(line)) is not None:
                mode, held = read._replace(level=held), None
            elif (level := _parse_level(line)) is not None:
                held = level
        except AimRangeError as exc:
            raise AimRangeError(f"line {number}: {exc}") from exc
        after_shot = shot is not None
    if burst is not None:
        raise AimRangeError(f"aim_burst line {burst[3]} has no aim_range line")
    return impacts


def read_aim_burst(lines: Iterable[str]) -> dict[str, object]:
    """The burst document: per weapon and distance, the spread of the single shots and of burst rounds."""
    # (weapon, distance) -> set name -> angles
    angles: dict[tuple[str, float], dict[str, list[float]]] = {}
    for impact in _impacts(lines):
        sets = angles.setdefault((impact.shot.weapon, impact.shot.distance), {})
        value = _angle(impact.shot)
        if impact.round_number is None:
            # A single shot counts only in the default mode, the one the burst runs in.
            if impact.mode == _MODE_DEFAULT:
                sets.setdefault("single", []).append(value)
            continue
        for name, rounds in SETS:
            if rounds is not None and impact.round_number <= rounds:
                sets.setdefault(name, []).append(value)
    entries: list[dict[str, object]] = []
    for (weapon, distance), sets in sorted(angles.items()):
        entry: dict[str, object] = {"weapon": weapon, "distance": distance}
        for name, _ in SETS:
            values = sets.get(name)
            if values:
                entry[name] = {
                    "shots": len(values),
                    "rms": round(math.sqrt(sum(v * v for v in values) / len(values)), DECIMALS) + 0.0,
                    "radius": round(max(values), DECIMALS) + 0.0,
                }
        entries.append(entry)
    return {"schema_version": SCHEMA_VERSION, "groups": entries}


def to_json(document: dict[str, object]) -> str:
    return dumps(document).decode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Spread of burst rounds against single shots, by weapon and distance.")
    parser.add_argument(
        "log", type=Path, nargs="+", help="game logs with the mapgen_puppet aim_burst and aim_range lines"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        lines = [line for log in args.log for line in log.read_text(encoding="utf-8").splitlines()]
        document = read_aim_burst(lines)
    except (OSError, ValueError) as exc:
        print(f"aim_burst: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(to_json(document), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
