"""Comparing the engine measurement with the theater's weapon numbers.

Where both the theater report (``mapgen theater-records``) and ``measure.json`` hold a value for a weapon,
the two must agree, so a wrong measurement or a wrong theater reading shows up:

- the **fire cycle**: the theater's ``rounds_per_minute`` gives ``60 / rpm`` seconds, and the measured
  ``fire`` cycle must be within ``CYCLE_TOLERANCE`` of it. The engine rounds a weapon's cycle up to whole
  server ticks (the measured cycles are multiples of one tick, ``1 / TICK_RATE`` s), so the measured value
  can be up to one tick above the theater's, and the tolerance allows one tick either way.
- the **magazine capacity**: the theater's ``ammo_clip/clip_max_rounds`` and the measured ``magazine`` must be
  equal.
- the **health lost per bullet** (each row of ``damage``): the ammo's ``damage`` curve at the distance (flat
  outside its first and last point, linear between points) times the ammo's hit group factor times the
  player's hit group factor, times the armour item's hit group factor when the target wore armour, capped at
  ``TARGET_HEALTH`` (the server sets each spawn's health to 100) after every factor. Armour also adds its
  ``penetration_power_loss`` (0 unset) to the bullet's penetration value, and the ammo's ``PenetrationDamage``
  curve at that value scales the damage (``TraceBullet`` in server_srv.so, sha256
  5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483, at 0x2129fe and 0x212d4e); a bullet whose
  ``PenetrationPower`` at the distance does not exceed the loss stops in the plate, and its row is reported.
  The engine reports the loss as a whole number: ``CINSPlayer::OnTakeDamage`` adds 0.5 to the damage and
  truncates (at 0x6a04ea of the same library), so the expected value is rounded the same way
  (``engine_damage``), and the measured loss must be within ``DAMAGE_TOLERANCE`` health point of that whole
  number. The theater does not
  settle how the hit group factors combine, which the measurement checks: a row whose curve or any needed
  factor the theater does not set, or that has no counted try, is reported with its measured value and the
  result ``reported``, which neither passes nor fails.

A weapon with only one of the two values for a quantity is not compared for it (the stock theater sets no
rate of fire for 21 weapons). The module uses only the standard library, because the engine gate runs
without the project's virtualenv. The theater report is read as plain JSON: it holds numbers and key paths,
never theater text. The output is sorted, so the same inputs give the same bytes.
"""

from __future__ import annotations

import argparse
import itertools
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
TARGET_HEALTH = 100.0
DAMAGE_TOLERANCE = 1.0
NO_ARMOUR = "none"
CURVE_PREFIX = "damage/"
PENETRATION_DAMAGE_PREFIX = "penetrationdamage/"
PENETRATION_POWER_PREFIX = "penetrationpower/"
PENETRATION_LOSS_KEY = "penetration_power_loss"
AMMO_GROUP_PREFIX = "damagehitgroups/hitgroup_"
PLAYER_GROUP_PREFIX = "damage/damagehitgroups/hitgroup_"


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


def _definitions(report: Mapping[str, object], section: str) -> dict[str, dict[str, float]]:
    """The numeric values of each definition of a report section, by definition name."""
    records = report.get("records")
    rows = records.get(section) if isinstance(records, Mapping) else None
    out: dict[str, dict[str, float]] = {}
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, Mapping) and isinstance(row.get("name"), str):
            out[str(row["name"])] = _numbers(row.get("values"))
    return out


def _numbers(values: object) -> dict[str, float]:
    found: dict[str, float] = {}
    if isinstance(values, Mapping):
        for key, entry in values.items():
            number = _number(entry.get("value")) if isinstance(entry, Mapping) else None
            if number is not None:
                found[str(key)] = number
    return found


def curve_at(values: Mapping[str, float], distance: float, prefix: str = CURVE_PREFIX) -> float | None:
    """The curve under ``prefix`` (``damage`` by default) at ``distance``: flat before the first point and
    after the last, else linear; ``None`` when the theater sets no point of it."""
    points = sorted(
        (float(key[len(prefix) :]), value)
        for key, value in values.items()
        if key.startswith(prefix) and key[len(prefix) :].isdigit()
    )
    if not points:
        return None
    if distance <= points[0][0]:
        return points[0][1]
    for (d0, v0), (d1, v1) in itertools.pairwise(points):
        if distance <= d1:
            return v0 + (v1 - v0) * (distance - d0) / (d1 - d0)
    return points[-1][1]


def engine_damage(damage: float) -> int:
    """The whole health points the engine takes off for ``damage``: it adds 0.5 and truncates."""
    return math.floor(damage + 0.5)


def _damage_rows(theater: Mapping[str, object], measure: Mapping[str, object]) -> list[dict[str, object]]:
    damage = measure.get("damage") or []
    if not isinstance(damage, list):
        raise TheaterCompareError("measure document: damage is not a list")
    ammo, gear = _definitions(theater, "ammo"), _definitions(theater, "player_gear")
    player_block = theater.get("player")
    player = _numbers(player_block.get("values")) if isinstance(player_block, Mapping) else {}
    rows: list[dict[str, object]] = []
    for item in damage:
        if not isinstance(item, Mapping) or not all(
            isinstance(item.get(k), str) for k in ("weapon", "ammo", "armour", "hitgroup")
        ):
            raise TheaterCompareError("measure document: a damage row lacks weapon, ammo, armour or hitgroup")
        distance, lost = _number(item.get("distance")), _number(item.get("lost"))
        if distance is None:
            raise TheaterCompareError("measure document: a damage row has no distance")
        group, armour = str(item["hitgroup"]), str(item["armour"])
        values = ammo.get(str(item["ammo"]), {})
        factors = [
            curve_at(values, distance),
            values.get(AMMO_GROUP_PREFIX + group),
            player.get(PLAYER_GROUP_PREFIX + group),
        ]
        stopped = False
        if armour != NO_ARMOUR:
            worn = gear.get(armour, {})
            factors.append(worn.get(f"damagehitgroups/hitgroup_{group}"))
            # The plate adds its penetration loss (0 unset) to the bullet's penetration value; the
            # ammo's penetration damage curve at that value scales the damage (an empty curve is 1),
            # and a bullet whose penetration power at the distance does not exceed the loss stops.
            loss = worn.get(PENETRATION_LOSS_KEY, 0.0)
            scale = curve_at(values, loss, PENETRATION_DAMAGE_PREFIX)
            factors.append(1.0 if scale is None else scale)
            power = curve_at(values, distance, PENETRATION_POWER_PREFIX)
            stopped = power is not None and power - loss <= 0
        want: float | None = None
        if not stopped and all(f is not None for f in factors):
            want = 1.0
            for f in factors:
                assert f is not None
                want *= f
            want = min(want, TARGET_HEALTH)
        if want is None or lost is None:
            result = "reported"
        else:
            result = "ok" if abs(lost - engine_damage(want)) <= DAMAGE_TOLERANCE else "mismatch"
        rows.append(
            {
                "weapon": str(item["weapon"]),
                "quantity": "damage_lost",
                "ammo": str(item["ammo"]),
                "armour": armour,
                "hitgroup": group,
                "distance": distance,
                "theater": None if want is None else round(want, 6),
                "measured": lost,
                "tolerance": DAMAGE_TOLERANCE,
                "result": result,
            }
        )
    return rows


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
    rows.extend(_damage_rows(theater, measure))
    rows.sort(
        key=lambda row: (
            str(row["weapon"]),
            str(row["quantity"]),
            str(row.get("ammo", "")),
            str(row.get("armour", "")),
            str(row.get("hitgroup", "")),
            float(row.get("distance", 0.0)),  # ty: ignore[invalid-argument-type]
        )
    )
    return {"schema_version": SCHEMA_VERSION, "pass": all(r["result"] != "mismatch" for r in rows), "rows": rows}


def failure_lines(report: Mapping[str, object]) -> list[str]:
    """One line for each mismatch, naming the weapon, the quantity and both values."""
    rows = report["rows"]
    assert isinstance(rows, list)
    return [
        f"{row['weapon']} {row['quantity']}: theater {row['theater']}, measured {row['measured']} "
        f"(tolerance {row['tolerance']})"
        for row in rows
        if row["result"] == "mismatch"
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
