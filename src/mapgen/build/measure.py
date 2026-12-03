"""Reading the ``mapgen_puppet measure`` game-log lines of an engine measurement run.

A puppet in the measurement map (``tests/fixtures/src/build_fixtures.py``, ``fixture_measure``) jumps,
mantles and reloads, and the plugin logs one line per try. This module turns those lines into one JSON
document (``docs/dev/puppet-protocol.md``, "Measurement lines", is the contract):

- ``jump_apex``: the highest rise of the puppet in a plain jump on flat ground, in units.
- ``mantle``: for each input variant, the highest ledge height that a try cleared. A mantle line carries
  the puppet's standing and end positions; the try cleared its ledge when the puppet ended on the floor,
  at most ``LEDGE_SLACK`` units below the ledge's top and with its origin no more than ``HALF_WIDTH``
  short of the ledge's face, which is ``LEDGE_AHEAD`` units east of the station. The plugin stops a try
  by the same rule.
- ``reload``: for each weapon and each kind of reload, the median reload time: from ``+reload`` to the end of
  the reload for a magazine weapon, and to the first loaded round for a weapon that reloads round by round. A
  ``tactical`` reload starts with rounds left in the magazine; an ``empty`` reload starts after the puppet fired
  the weapon dry. Each entry also gives ``clip_after``, the rounds in the magazine (``m_iClip1``) at the end of
  the reload; every try of a weapon and kind must give the same value. A closed-bolt weapon can hold one more
  round after a tactical reload than after an empty one, the round in the chamber.
- ``fire``: for each weapon, the median fire cycle (``m_flNextPrimaryAttack`` after a shot less the game time
  of the shot) and the magazine size; every try of a weapon must give the same magazine.
- ``reload_round``: for each weapon that reloads round by round (tube-fed shotguns, the Mosin), the median
  time from one loaded round to the next. A weapon that loads its magazine at once has no entry.

The weapon classnames come from the theater of the round server, so the class of each weapon comes from a
table the operator returns with the values; a weapon that the table does not list is an error. The log is
untrusted input: a malformed measurement line stops the read with ``MeasureError``. Lines that are not
measurement lines are ignored. The output is sorted and has no timestamps, so the same log gives the same
bytes.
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

SCHEMA_VERSION = 3
RELOAD_KINDS = ("empty", "tactical")
WEAPON_CLASSES = ("lmg", "rifle", "shotgun", "smg", "sniper")
MAX_LINE = 512
MAX_HEIGHT = 1000.0
MAX_SECONDS = 600.0
MAX_COORD = 32768.0
MAX_CYCLE = 60.0
MAX_MAGAZINE = 1000
# The ledges of fixture_measure: each face is LEDGE_AHEAD units east (+x) of its station. A standing
# origin at most LEDGE_SLACK below the top, and no more than HALF_WIDTH (half a player's hull) short of
# the face, rests on the ledge.
LEDGE_AHEAD = 64.0
LEDGE_SLACK = 2.0
HALF_WIDTH = 16.0
_POSITION = ("start_x", "start_y", "start_z", "end_x", "end_y", "end_z")

_LINE = re.compile(r"mapgen_puppet measure (?P<kind>\S+)(?P<rest>.*)$")
_PAIR = re.compile(r"^(?P<key>[a-z_]{1,16})=(?P<value>[A-Za-z0-9_.\-]{1,64})$")
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_FIELDS = {
    "jump_apex": {"map", "uid", "apex"},
    "mantle": {"map", "uid", "variant", "height", "on_ground", *_POSITION},
    "reload": {"map", "uid", "weapon", "kind", "seconds", "clip_after"},
    "fire": {"map", "uid", "weapon", "magazine", "cycle"},
    "reload_round": {"map", "uid", "weapon", "seconds"},
}


class MeasureError(ValueError):
    """A measurement line or the weapon class table is not valid."""


def _number(fields: Mapping[str, str], key: str, upper: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise MeasureError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= upper:
        raise MeasureError(f"{key} is out of range: {fields[key]!r}")
    return value


def _coord(fields: Mapping[str, str], key: str) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise MeasureError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or abs(value) > MAX_COORD:
        raise MeasureError(f"{key} is out of range: {fields[key]!r}")
    return value


def _positive(fields: Mapping[str, str], key: str, upper: float) -> float:
    value = _number(fields, key, upper)
    if value == 0.0:
        raise MeasureError(f"{key} must be above zero: {fields[key]!r}")
    return value


def _rounds(fields: Mapping[str, str], key: str, lowest: int) -> int:
    text = fields[key]
    if not text.isdigit() or not lowest <= int(text) <= MAX_MAGAZINE:
        raise MeasureError(f"{key} is not a round count from {lowest} to {MAX_MAGAZINE}: {text!r}")
    return int(text)


def _same(table: dict[tuple[str, str], int], key: tuple[str, str], value: int, what: str) -> None:
    if table.setdefault(key, value) != value:
        raise MeasureError(f"weapon {key[0]!r} gave {what} of {table[key]} and {value}")


def mantle_cleared(height: float, start: tuple[float, float], end: tuple[float, float], on_ground: bool) -> bool:
    """Whether a mantle try that started standing at ``start`` and ended at ``end`` (x, z) stands on its ledge."""
    on_top = end[1] >= start[1] + height - LEDGE_SLACK
    past_face = end[0] >= start[0] + LEDGE_AHEAD - HALF_WIDTH
    return on_ground and on_top and past_face


def _name(fields: Mapping[str, str], key: str) -> str:
    if not _NAME.match(fields[key]):
        raise MeasureError(f"{key} is not a name: {fields[key]!r}")
    return fields[key]


def _parse_line(text: str) -> tuple[str, dict[str, str]] | None:
    if len(text) > MAX_LINE:
        raise MeasureError("a log line is too long")
    found = _LINE.search(text)
    if found is None:
        return None
    kind = found["kind"]
    if kind not in _FIELDS:
        raise MeasureError(f"unknown measurement kind {kind!r}")
    fields: dict[str, str] = {}
    for token in found["rest"].split():
        pair = _PAIR.match(token)
        if pair is None or pair["key"] in fields:
            raise MeasureError(f"bad field {token!r} in a {kind} line")
        fields[pair["key"]] = pair["value"]
    if set(fields) != _FIELDS[kind]:
        raise MeasureError(f"a {kind} line needs the fields {sorted(_FIELDS[kind])}, got {sorted(fields)}")
    return kind, fields


def check_classes(classes: Mapping[str, str]) -> None:
    for weapon, name in classes.items():
        if name not in WEAPON_CLASSES:
            raise MeasureError(f"weapon {weapon!r} has class {name!r}; the classes are {list(WEAPON_CLASSES)}")


def read_measurements(lines: Iterable[str], classes: Mapping[str, str]) -> dict[str, object]:
    """The measurement document of the lines. ``classes`` maps a weapon classname to its weapon class."""
    check_classes(classes)
    maps: set[str] = set()
    apexes: list[float] = []
    mantle: dict[str, list[tuple[float, bool]]] = {}
    reloads: dict[tuple[str, str], list[float]] = {}
    capacities: dict[tuple[str, str], int] = {}
    cycles: dict[str, list[float]] = {}
    magazines: dict[tuple[str, str], int] = {}
    rounds: dict[str, list[float]] = {}
    for text in lines:
        parsed = _parse_line(text.rstrip("\n"))
        if parsed is None:
            continue
        kind, fields = parsed
        maps.add(_name(fields, "map"))
        _number(fields, "uid", 1e10)
        if kind == "jump_apex":
            apexes.append(_number(fields, "apex", MAX_HEIGHT))
        elif kind == "mantle":
            if fields["on_ground"] not in ("0", "1"):
                raise MeasureError(f"on_ground must be 0 or 1: {fields['on_ground']!r}")
            height = _number(fields, "height", MAX_HEIGHT)
            x0, _, z0, x1, _, z1 = (_coord(fields, key) for key in _POSITION)
            cleared = mantle_cleared(height, (x0, z0), (x1, z1), fields["on_ground"] == "1")
            mantle.setdefault(_name(fields, "variant"), []).append((height, cleared))
        else:
            weapon = _name(fields, "weapon")
            if weapon not in classes:
                raise MeasureError(f"weapon {weapon!r} has no class in the class table")
            if kind == "reload":
                reload_kind = fields["kind"]
                if reload_kind not in RELOAD_KINDS:
                    raise MeasureError(f"kind must be one of {list(RELOAD_KINDS)}: {reload_kind!r}")
                _same(capacities, (weapon, reload_kind), _rounds(fields, "clip_after", 0), "clip_after values")
                reloads.setdefault((weapon, reload_kind), []).append(_number(fields, "seconds", MAX_SECONDS))
            elif kind == "reload_round":
                rounds.setdefault(weapon, []).append(_positive(fields, "seconds", MAX_CYCLE))
            else:
                _same(magazines, (weapon, "fire"), _rounds(fields, "magazine", 1), "magazines")
                cycles.setdefault(weapon, []).append(_positive(fields, "cycle", MAX_CYCLE))
    if len(maps) > 1:
        raise MeasureError(f"the lines come from several maps: {sorted(maps)}")

    def by_class(table: Mapping[str, list[float]]) -> list[tuple[str, list[float]]]:
        return sorted(table.items(), key=lambda item: (classes[item[0]], item[0]))

    return {
        "schema_version": SCHEMA_VERSION,
        "map": next(iter(maps), None),
        "jump_apex": None if not apexes else {"value": max(apexes), "tries": len(apexes)},
        "mantle": [
            {
                "variant": variant,
                "highest_cleared": max((h for h, ok in tries if ok), default=None),
                "tries": len(tries),
            }
            for variant, tries in sorted(mantle.items())
        ],
        "reload": [
            {
                "weapon": weapon,
                "class": classes[weapon],
                "kind": reload_kind,
                "seconds": statistics.median(times),
                "clip_after": capacities[(weapon, reload_kind)],
                "tries": len(times),
            }
            for (weapon, reload_kind), times in sorted(
                reloads.items(), key=lambda item: (classes[item[0][0]], item[0][0], item[0][1])
            )
        ],
        "fire": [
            {
                "weapon": weapon,
                "class": classes[weapon],
                "cycle_seconds": statistics.median(times),
                "magazine": magazines[(weapon, "fire")],
                "tries": len(times),
            }
            for weapon, times in by_class(cycles)
        ],
        "reload_round": [
            {"weapon": weapon, "class": classes[weapon], "seconds": statistics.median(times), "tries": len(times)}
            for weapon, times in by_class(rounds)
        ],
    }


def to_json(document: Mapping[str, object]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn engine measurement log lines into JSON.")
    parser.add_argument("log", type=Path, help="the game log with the mapgen_puppet measure lines")
    parser.add_argument("classes", type=Path, help='JSON file: {"weapon classname": "rifle|smg|shotgun|sniper|lmg"}')
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        table = json.loads(args.classes.read_text(encoding="utf-8"))
        if not isinstance(table, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in table.items()):
            raise MeasureError("the class table must map names to class names")
        document = read_measurements(args.log.read_text(encoding="utf-8").splitlines(), table)
    except (OSError, ValueError) as exc:
        print(f"measure: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(to_json(document), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
