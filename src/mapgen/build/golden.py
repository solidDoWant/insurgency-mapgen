"""Comparing an engine check's results with the golden values in the repository.

An engine check runs the measurement puppet (``mapgen.build.measure`` reads its lines into ``measure.json``)
and the aim test (``mapgen.build.aim`` gives ``aim.json``). ``tests/fixtures/engine_golden.json`` holds,
for each measured quantity, the expected value and a tolerance; it holds numbers only, never engine output.

Each quantity has a dotted name into the measurement document (see ``flatten``) and a status:

- ``measured``: the value must be in the results and within ``tolerance`` of ``expected`` (a string,
  such as a fire mode, must be equal). A value that is missing fails the check, so a value that was
  measured once cannot disappear without a failure.
- ``pending``: not measured yet. The check reports it and does not fail on it.
- ``known_failure``: wrong today for a known reason. The check reports it and does not fail on it while it
  stays wrong. Once it is right, the check fails until the golden file marks it ``measured``, so the
  value is guarded from then on.

A value with no data (``no_data``) fails the check whether it is ``measured`` or ``known_failure``: a
known failure must show the value it is wrong with, or the check could not see it become right.

A fire-control test in which the teammate never stood in the line of fire (``in_line_commands`` is 0 or
missing) tested nothing: a gate that never holds a shot gives the same counts. Every ``fire_control``
value of the golden file then has the result ``teammate_never_in_line``, which fails the check whatever
the value's status.

A light row in which the bot fired in none of its tries (``shot`` is ``no``, with at least one try) has no
``first_shot``. The golden value ``light.AREA.STATION.first_shot`` then has the result ``not_observed``:
it is reported and does not fail the check, because a short check can have a room without a shot by
chance. A room with no light row, or a light row with no tries, still has the result ``missing``.

The aim test is one entry with the same statuses: it passes when the aim document passes. An aim
document with no view or with a planned view in ``missing``, or no aim document, has no data. The
aim-distance test is the entry ``aim_range``, the same way: it passes when ``mapgen.build.aim_range_check``
passes the aim-range document, and has no data without one or with a planned distance short of shots.

The cache values (``cache_health`` and ``cache.*``) come only from the cache runs, which a check plays only when it
asks for them. A check without them reports each cache value that is not ``pending`` as ``not_run``, which does not
fail the check; a check with them treats the cache values like any other. The output is sorted, so the same inputs
give the same bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

from mapgen.build import aim_range_check
from mapgen.build.measure_light import DEFAULT_STATION as LIGHT_DEFAULT_STATION

SCHEMA_VERSION = 1
STATUSES = ("known_failure", "measured", "pending")
# Results that fail the check.
FAILING = ("mismatch", "missing", "no_data", "now_passes", "teammate_never_in_line")
AIM = "aim"
AIM_RANGE = "aim_range"
FIRE_CONTROL = "fire_control"
# The engine check's cache run (``mapgen.build.engine_check``) and the values that only it measures. The gate runs
# on the standard library alone, so the names are kept here rather than imported from that module.
CACHE_RUNS = ("cache-attacker",)
CACHE_HEALTH = "cache_health"
CACHE_PREFIX = "cache."

Value = float | int | str


# The list sections of the measurement document: the fields that name a row, and its quantities.
_LISTS = (
    ("mantle", ("variant",), ("highest_cleared",)),
    ("fire", ("weapon",), ("cycle_seconds", "magazine", "mode")),
    ("reload", ("weapon", "kind"), ("seconds", "clip_after")),
    ("reload_round", ("weapon",), ("seconds",)),
    ("round_by_round", ("weapon",), ("first_round_seconds", "round_seconds", "chamber_seconds")),
    (
        "slide",
        ("variant", "ground", "weapon"),
        (
            "slid",
            "distance",
            "seconds",
            "start_speed",
            "end_speed",
            "eye",
            "crouch_eye",
            "stance_end",
            "fires",
            "aims",
            "state",
        ),
    ),
    ("rack", ("weapon", "source", "variant"), ("ready", "shot", "first_shot")),
    ("rack_extra", ("weapon", "source"), ("draw_seconds", "fire_seconds")),
    ("rack_kit", ("source", "kit"), ("weapons", "seconds")),
    ("grenade", ("weapon", "mode", "cook"), ("from_pin", "from_release", "distance")),
    ("grenade_fuse", ("weapon", "mode"), ("fuse_seconds", "fuse_start")),
    ("grenade_cancel", ("weapon", "input"), ("detonated", "kept", "seconds")),
    ("grenade_death", ("weapon",), ("dropped", "offset", "detonate", "from_pin", "fire", "teammate_damage")),
    ("door", ("door", "input"), ("opened", "open_seconds", "pass_seconds", "closes", "close_seconds")),
    ("door_shot", ("door",), ("bullets_pass",)),
    ("breakable", ("target", "cause"), ("broke", "health", "damage")),
    (
        "grenade_bounce",
        ("item", "surface"),
        ("first_contact", "x_travel", "side_travel", "rebound", "wall_speed_kept", "settled"),
    ),
    ("lean", ("stance", "lean"), ("ticks", "moved")),
    ("stance_ticks", ("weapon", "from", "to"), ("ticks",)),
    (
        "pickup",
        ("weapon", "held"),
        ("picked", "longest_picked", "shortest_missed", "seconds", "swapped", "slot", "clip_kept", "reserve", "gained"),
    ),
    ("pickup_load", ("weapon", "carried"), ("loads",)),
    ("drop_life", ("weapon",), ("removed", "lasted")),
    ("drop_limit", ("weapon",), ("remaining", "capped")),
    ("ladder", ("direction",), ("speed", "mount", "dismount", "eye_low", "eye_high", "fires", "aims")),
    ("ladder_exit", ("input",), ("left", "speed")),
    ("crouch_gap", ("stance",), ("lowest_passed", "highest_blocked")),
    ("light", ("area", "station"), ("shot_share", "first_shot")),
    ("flash", ("sight", "distance", "angle"), ("duration", "alpha")),
    ("cache", ("team", "cause", "weapon", "distance"), ("lost", "destroyed")),
    ("suppression", ("weapon", "path", "distance"), ("rise",)),
    ("suppression_spread", ("weapon", "level"), ("median", "max")),
    ("suppression_sway", ("weapon", "level"), ("median", "max", "speed")),
)
_SLIDE_THRESHOLDS = ("sprint", "gap")
# Row keys that a measure document written before the key existed leaves out, with the value that the
# absence means: a light row without a station is from the near station, as a light line without one is.
_KEY_DEFAULTS = {("light", "station"): LIGHT_DEFAULT_STATION}


def _unshot_lights(measure: Mapping[str, object]) -> set[str]:
    """The names of the ``first_shot`` values of the light rows with tries and no shot in any of them."""
    names: set[str] = set()
    for row in _rows(measure, "light"):
        tries = row.get("tries")
        if row.get("shot") == "no" and isinstance(tries, int) and not isinstance(tries, bool) and tries > 0:
            station = row.get("station", LIGHT_DEFAULT_STATION)
            names.add(f"light.{row.get('area')}.{station}.first_shot")
    return names


class GoldenError(ValueError):
    """A golden file or a results document the comparator cannot read."""


def _rows(document: Mapping[str, object], key: str) -> list[Mapping[str, object]]:
    rows = document.get(key) or []
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise GoldenError(f"measure document: {key} is not a list of objects")
    return rows


def _slide_thresholds(document: Mapping[str, object]) -> dict[str, object]:
    thresholds = document.get("slide_thresholds")
    if not isinstance(thresholds, Mapping):
        return {}
    out: dict[str, object] = {}
    for what in _SLIDE_THRESHOLDS:
        bounds = thresholds.get(what)
        if isinstance(bounds, Mapping):
            for key in ("shortest_slid", "longest_failed"):
                out[f"slide_thresholds.{what}.{key}"] = bounds.get(key)
    return out


def _suppression_decay(document: Mapping[str, object]) -> dict[str, object]:
    decay = document.get("suppression_decay")
    if not isinstance(decay, Mapping):
        return {}
    return {f"suppression_decay.{key}": decay.get(key) for key in ("hold", "rate")}


def flatten(document: Mapping[str, object]) -> dict[str, Value]:
    """The quantities of a measurement document by dotted name, nulls left out.

    ``jump_apex``; ``mantle.VARIANT.highest_cleared``; ``fire.WEAPON.cycle_seconds|magazine|mode``;
    ``reload.WEAPON.KIND.seconds|clip_after``; ``reload_round.WEAPON.seconds``;
    ``round_by_round.WEAPON.first_round_seconds|round_seconds|chamber_seconds``;
    ``fire_control.shots_in_line|teammate_hits|fired_when_clear``;
    ``slide.VARIANT.GROUND.WEAPON.slid|distance|seconds|start_speed|end_speed|eye|crouch_eye|stance_end|fires|aims|state``;
    ``slide_thresholds.sprint|gap.shortest_slid|longest_failed``;
    ``rack.WEAPON.SOURCE.VARIANT.ready|shot|first_shot``; ``rack_extra.WEAPON.SOURCE.draw_seconds|fire_seconds``;
    ``rack_kit.SOURCE.KIT.weapons|seconds``; ``grenade.WEAPON.MODE.COOK.from_pin|from_release|distance``;
    ``grenade_fuse.WEAPON.MODE.fuse_seconds|fuse_start``; ``grenade_cancel.WEAPON.INPUT.detonated|kept|seconds``;
    ``grenade_bounce.ITEM.SURFACE.first_contact|x_travel|side_travel|rebound|wall_speed_kept|settled``;
    ``grenade_death.WEAPON.dropped|offset|detonate|from_pin|fire|teammate_damage``;
    ``door.DOOR.INPUT.opened|open_seconds|pass_seconds|closes|close_seconds``; ``door_shot.DOOR.bullets_pass``;
    ``breakable.TARGET.CAUSE.broke|health|damage``;
    ``pickup.WEAPON.HELD.picked|longest_picked|shortest_missed|seconds|swapped|slot|clip_kept|reserve|gained``;
    ``pickup_load.WEAPON.CARRIED.loads``; ``drop_life.WEAPON.removed|lasted``;
    ``drop_limit.WEAPON.remaining|capped``;
    ``ladder.DIRECTION.speed|mount|dismount|eye_low|eye_high|fires|aims``; ``ladder_exit.INPUT.left|speed``;
    ``crouch_eye``; ``crouch_gap.STANCE.lowest_passed|highest_blocked``; ``lean.STANCE.SIDE.ticks|moved``;
    ``stance_ticks.WEAPON.FROM.TO.ticks``;
    ``light.AREA.STATION.shot_share|first_shot``; ``flash.SIGHT.DISTANCE.ANGLE.duration|alpha``;
    ``cache_health``; ``cache.TEAM.CAUSE.WEAPON.DISTANCE.lost|destroyed``;
    ``suppression.WEAPON.PATH.DISTANCE.rise``; ``suppression_decay.hold|rate``;
    ``suppression_spread.WEAPON.LEVEL.median|max``; ``suppression_sway.WEAPON.LEVEL.median|max|speed``.
    """
    out: dict[str, object] = {}
    apex = document.get("jump_apex")
    if isinstance(apex, Mapping):
        out["jump_apex"] = apex.get("value")
    for scalar in ("crouch_eye", "cache_health"):
        measured = document.get(scalar)
        if isinstance(measured, Mapping):
            out[scalar] = measured.get("value")
    for section, keys, quantities in _LISTS:
        for row in _rows(document, section):
            prefix = ".".join([section, *(str(row.get(key, _KEY_DEFAULTS.get((section, key)))) for key in keys)])
            for quantity in quantities:
                out[f"{prefix}.{quantity}"] = row.get(quantity)
    control = document.get("fire_control")
    if isinstance(control, Mapping):
        for key in ("shots_in_line", "teammate_hits", "fired_when_clear"):
            out[f"fire_control.{key}"] = control.get(key)
    out.update(_slide_thresholds(document))
    out.update(_suppression_decay(document))
    values: dict[str, Value] = {}
    for name, value in out.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            raise GoldenError(f"measure document: {name} is not a number or a string")
        values[name] = value
    return values


def _check_entry(entry: object) -> Mapping[str, object]:
    if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
        raise GoldenError("golden: every value needs a name")
    name = entry["name"]
    status = entry.get("status")
    if status not in STATUSES:
        raise GoldenError(f"golden: {name} has status {status!r}, wants one of {STATUSES}")
    if status == "pending" or name in (AIM, AIM_RANGE):
        return entry
    expected = entry.get("expected")
    if isinstance(expected, str):
        return entry
    tolerance = entry.get("tolerance")
    numbers = (expected, tolerance)
    if any(isinstance(n, bool) or not isinstance(n, int | float) or not math.isfinite(n) for n in numbers):
        raise GoldenError(f"golden: {name} needs a number or string expected and a number tolerance")
    assert isinstance(tolerance, int | float)
    if tolerance < 0:
        raise GoldenError(f"golden: {name} has a negative tolerance")
    return entry


def _positive(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0


def _matches(entry: Mapping[str, object], actual: Value) -> bool:
    expected = entry["expected"]
    if isinstance(expected, str) or isinstance(actual, str):
        return expected == actual
    tolerance = entry["tolerance"]
    assert isinstance(expected, int | float)
    assert isinstance(tolerance, int | float)
    return abs(actual - expected) <= tolerance


def _test_passes(aim: Mapping[str, object] | None) -> bool | None:
    """Whether the aim document passes; None without data.

    A planned view without a bullet on the wall is no data, so a known failure cannot hide there."""
    views = None if aim is None else aim.get("views")
    return aim.get("pass") is True if aim is not None and views and not aim.get("missing") else None


def _range_passes(verdict: Mapping[str, object] | None) -> bool | None:
    """Whether the aim-distance verdict passes; None without data."""
    return None if verdict is None or not verdict["data"] else verdict["pass"] is True


def compare(
    golden: Mapping[str, object],
    measure: Mapping[str, object],
    aim: Mapping[str, object] | None,
    aim_range: Mapping[str, object] | None = None,
    *,
    cache_ran: bool = True,
) -> dict[str, object]:
    """The check report: one result per golden value, and whether the check passes.

    With an aim-range document the report also holds its verdict (``aim_range``). ``cache_ran`` says whether the
    check played the cache runs; without them the cache values are ``not_run``."""
    entries = golden.get("values")
    if not isinstance(entries, list):
        raise GoldenError("golden: values is not a list")
    checked = [_check_entry(entry) for entry in entries]
    names = [entry["name"] for entry in checked]
    if len(set(names)) != len(names):
        raise GoldenError("golden: a value is listed twice")
    actuals = flatten(measure)
    unshot = _unshot_lights(measure)
    range_verdict = None if aim_range is None else aim_range_check.check(aim_range)
    control = measure.get(FIRE_CONTROL)
    never_in_line = isinstance(control, Mapping) and not _positive(control.get("in_line_commands"))
    results: list[dict[str, object]] = []
    for entry in sorted(checked, key=lambda e: str(e["name"])):
        name = str(entry["name"])
        status = entry["status"]
        actual: Value | bool | None
        if name in (AIM, AIM_RANGE):
            actual = _test_passes(aim) if name == AIM else _range_passes(range_verdict)
            right = actual is True
        else:
            actual = actuals.get(name)
            right = actual is not None and status != "pending" and _matches(entry, actual)
        if never_in_line and name.startswith(f"{FIRE_CONTROL}."):
            result = "teammate_never_in_line"
        elif status == "pending" or (not cache_ran and _is_cache_value(name)):
            result = "pending" if status == "pending" else "not_run"
        elif status == "known_failure" and actual is None:
            result = "no_data"
        elif status == "known_failure":
            result = "now_passes" if right else "known_failure"
        elif actual is None:
            has_data = (name == AIM and aim is not None) or (name == AIM_RANGE and aim_range is not None)
            result = "no_data" if has_data else "not_observed" if name in unshot else "missing"
        else:
            result = "ok" if right else "mismatch"
        results.append(
            {
                "name": name,
                "status": status,
                "expected": entry.get("expected"),
                "tolerance": entry.get("tolerance"),
                "actual": actual,
                "result": result,
            }
        )
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "pass": not any(row["result"] in FAILING for row in results),
        "values": results,
    }
    if range_verdict is not None:
        report["aim_range"] = range_verdict
    return report


def _is_cache_value(name: str) -> bool:
    return name == CACHE_HEALTH or name.startswith(CACHE_PREFIX)


def cache_ran(summary: Mapping[str, object]) -> bool:
    """Whether the check of this ``summary.json`` played a cache run."""
    runs = summary.get("engine_runs")
    return isinstance(runs, list) and any(isinstance(run, Mapping) and run.get("name") in CACHE_RUNS for run in runs)


def to_json(document: Mapping[str, object]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def _load(path: Path) -> Mapping[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise GoldenError(f"{path} is not a JSON object")
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare engine check results with the golden values.")
    parser.add_argument("measure", type=Path, help="measure.json from mapgen.build.measure")
    parser.add_argument("--aim", type=Path, help="aim.json from mapgen.build.aim")
    parser.add_argument("--aim-range", type=Path, help="aim_range.json from mapgen.build.engine_check")
    parser.add_argument("--golden", type=Path, required=True, help="the golden values")
    parser.add_argument(
        "--without-cache", action="store_true", help="the check had no cache runs: report the cache values not_run"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = compare(
            _load(args.golden),
            _load(args.measure),
            None if args.aim is None else _load(args.aim),
            None if args.aim_range is None else _load(args.aim_range),
            cache_ran=not args.without_cache,
        )
    except (OSError, ValueError) as exc:
        print(f"golden: {exc}", file=sys.stderr)
        return 2
    args.out.write_text(to_json(report), encoding="utf-8")
    for row in report["values"]:  # ty: ignore[not-iterable]
        if row["result"] in FAILING:
            print(f"golden: {row['name']}: {row['result']} (expected {row['expected']}, got {row['actual']})")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
