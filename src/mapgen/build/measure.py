"""Reading the ``mapgen_puppet measure`` game-log lines of an engine measurement run.

A puppet in the measurement map (``tests/fixtures/src/build_fixtures.py``, ``fixture_measure``) jumps,
mantles and reloads, and the plugin logs one line per try. This module turns those lines into one JSON
document (``docs/dev/puppet-protocol.md``, "Measurement lines", is the contract):

- ``jump_apex``: the highest rise of the puppet in a plain jump on flat ground, in units.
- ``mantle``: for each input variant, the highest ledge height that a try cleared.
- ``reload``: for each weapon, the median time from ``+reload`` to the ammo count changing.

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

SCHEMA_VERSION = 1
WEAPON_CLASSES = ("lmg", "rifle", "shotgun", "smg", "sniper")
MAX_LINE = 512
MAX_HEIGHT = 1000.0
MAX_SECONDS = 600.0

_LINE = re.compile(r"mapgen_puppet measure (?P<kind>\S+)(?P<rest>.*)$")
_PAIR = re.compile(r"^(?P<key>[a-z_]{1,16})=(?P<value>[A-Za-z0-9_.\-]{1,64})$")
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_FIELDS = {
    "jump_apex": {"map", "uid", "apex"},
    "mantle": {"map", "uid", "variant", "height", "cleared"},
    "reload": {"map", "uid", "weapon", "seconds"},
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
    reloads: dict[str, list[float]] = {}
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
            if fields["cleared"] not in ("0", "1"):
                raise MeasureError(f"cleared must be 0 or 1: {fields['cleared']!r}")
            height = _number(fields, "height", MAX_HEIGHT)
            mantle.setdefault(_name(fields, "variant"), []).append((height, fields["cleared"] == "1"))
        else:
            weapon = _name(fields, "weapon")
            if weapon not in classes:
                raise MeasureError(f"weapon {weapon!r} has no class in the class table")
            reloads.setdefault(weapon, []).append(_number(fields, "seconds", MAX_SECONDS))
    if len(maps) > 1:
        raise MeasureError(f"the lines come from several maps: {sorted(maps)}")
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
                "seconds": statistics.median(times),
                "tries": len(times),
            }
            for weapon, times in sorted(reloads.items(), key=lambda item: (classes[item[0]], item[0]))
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
