"""Comparing the engine measurement with the theater's weapon numbers.

Where both the theater report (``mapgen theater-records``) and ``measure.json`` hold a value for a weapon,
the two must agree, so a wrong measurement or a wrong theater reading shows up:

- the **fire cycle**: the theater's ``rounds_per_minute`` gives ``60 / rpm`` seconds, and the measured
  ``fire`` cycle must be within ``CYCLE_TOLERANCE`` of it. The engine rounds a weapon's cycle up to whole
  server ticks (the measured cycles are multiples of one tick, ``1 / TICK_RATE`` s), so the measured value
  can be up to one tick above the theater's, and the tolerance allows one tick either way.
- the **magazine capacity**: the theater's ``ammo_clip/clip_max_rounds`` and the measured ``magazine`` must be
  equal.

A weapon with only one of the two values for a quantity is not compared for it (the stock theater sets no
rate of fire for 21 weapons). The module uses only the standard library, because the engine gate runs
without the project's virtualenv. The theater report is read as plain JSON: it holds numbers and key paths,
never theater text. The output is sorted, so the same inputs give the same bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

SCHEMA_VERSION = 1
TICK_RATE = 64
TICK_SECONDS = 1 / TICK_RATE
CYCLE_TOLERANCE = TICK_SECONDS
RPM_KEY = "rounds_per_minute"
CAPACITY_KEY = "ammo_clip/clip_max_rounds"


class TheaterCompareError(ValueError):
    """A theater report or a measurement document that this module cannot read."""


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def theater_values(report: Mapping[str, object]) -> dict[str, dict[str, float]]:
    """The rate of fire and the magazine capacity of each weapon in a theater report that holds them."""
    records = report.get("records")
    weapons = records.get("weapons") if isinstance(records, Mapping) else None
    if not isinstance(weapons, list):
        raise TheaterCompareError("theater report: records.weapons is not a list")
    out: dict[str, dict[str, float]] = {}
    for weapon in weapons:
        if not isinstance(weapon, Mapping) or not isinstance(weapon.get("name"), str):
            raise TheaterCompareError("theater report: a weapon has no name")
        values = weapon.get("values")
        if not isinstance(values, Mapping):
            raise TheaterCompareError(f"theater report: {weapon['name']} has no values")
        found: dict[str, float] = {}
        for field, key in ((RPM_KEY, "rpm"), (CAPACITY_KEY, "capacity")):
            entry = values.get(field)
            number = _number(entry.get("value")) if isinstance(entry, Mapping) else None
            if number is not None:
                found[key] = number
        out[str(weapon["name"])] = found
    return out


def compare(theater: Mapping[str, object], measure: Mapping[str, object]) -> dict[str, object]:
    """One row per weapon and quantity that both documents give, and whether every row agrees."""
    expected = theater_values(theater)
    fires = measure.get("fire") or []
    if not isinstance(fires, list):
        raise TheaterCompareError("measure document: fire is not a list")
    rows: list[dict[str, object]] = []
    for fire in fires:
        if not isinstance(fire, Mapping) or not isinstance(fire.get("weapon"), str):
            raise TheaterCompareError("measure document: a fire row has no weapon")
        weapon = str(fire["weapon"])
        known = expected.get(weapon, {})
        cycle = _number(fire.get("cycle_seconds"))
        if "rpm" in known and known["rpm"] > 0 and cycle is not None:
            want = 60.0 / known["rpm"]
            rows.append(
                {
                    "weapon": weapon,
                    "quantity": "fire_cycle_seconds",
                    "theater": round(want, 6),
                    "measured": cycle,
                    "tolerance": round(CYCLE_TOLERANCE, 6),
                    "result": "ok" if abs(cycle - want) <= CYCLE_TOLERANCE else "mismatch",
                }
            )
        magazine = _number(fire.get("magazine"))
        if "capacity" in known and magazine is not None:
            rows.append(
                {
                    "weapon": weapon,
                    "quantity": "magazine_capacity",
                    "theater": known["capacity"],
                    "measured": magazine,
                    "tolerance": 0,
                    "result": "ok" if magazine == known["capacity"] else "mismatch",
                }
            )
    rows.sort(key=lambda row: (str(row["weapon"]), str(row["quantity"])))
    return {"schema_version": SCHEMA_VERSION, "pass": all(r["result"] == "ok" for r in rows), "rows": rows}


def failure_lines(report: Mapping[str, object]) -> list[str]:
    """One line for each mismatch, naming the weapon, the quantity and both values."""
    rows = report["rows"]
    assert isinstance(rows, list)
    return [
        f"{row['weapon']} {row['quantity']}: theater {row['theater']}, measured {row['measured']} "
        f"(tolerance {row['tolerance']})"
        for row in rows
        if row["result"] != "ok"
    ]


def to_json(document: Mapping[str, object]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def load(path: Path) -> Mapping[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TheaterCompareError(f"{path} is not a JSON object")
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare measure.json with a theater report.")
    parser.add_argument("measure", type=Path, help="measure.json from an engine check")
    parser.add_argument("theater", type=Path, help="the report of `mapgen theater-records`")
    parser.add_argument("--out", type=Path, help="write the comparison JSON here")
    args = parser.parse_args(argv)
    try:
        report = compare(load(args.theater), load(args.measure))
    except (OSError, ValueError) as exc:
        print(f"theater compare: {exc}", file=sys.stderr)
        return 2
    if args.out is not None:
        args.out.write_text(to_json(report), encoding="utf-8")
    for line in failure_lines(report):
        print(f"theater compare: {line}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
