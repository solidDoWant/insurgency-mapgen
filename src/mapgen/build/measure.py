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
  the reload, the same span for every weapon and kind. A ``tactical`` reload starts with rounds left in the
  magazine; an ``empty`` reload starts after the puppet fired the weapon dry. Each entry also gives
  ``clip_after``, the rounds in the magazine (``m_iClip1``) at the end of the reload, taken only from the
  lines with ``full=1`` (a line without the field counts as ``full=1``); every such try of a weapon and
  kind must give the same value, and it is null when the weapon and kind have none. A ``full=0`` line
  loaded a part-used magazine (the plugin could not fill the magazine inventory): its time counts, its
  clip does not. A closed-bolt weapon can hold one more
  round after a tactical reload than after an empty one, the round in the chamber.
- ``fire``: for each weapon, the median fire cycle, the magazine size (from the weapon's data) and the fire
  ``mode``. The puppet taps the trigger once, then holds it: an ``auto`` weapon keeps firing and its cycle is
  the mean interval between its held shots; a ``semi`` weapon fires no second shot and its cycle is
  ``m_flNextPrimaryAttack`` after the tapped shot less the game time of the tap. Every try of a weapon must
  give the same magazine and mode.
- ``reload_round``: for each weapon that reloads round by round (tube-fed shotguns, the Mosin), the median
  time from one loaded round to the next. A weapon that loads its magazine at once has no entry.
- ``round_by_round``: for each weapon with ``reload_round`` lines, its four numbers together:
  ``first_round_seconds``, the median time from ``+reload`` to the first round of a tactical reload;
  ``round_seconds``, the median time per round after that; ``chamber_seconds``, the extra time of an
  empty reload; and ``interrupt``, the tries that pressed fire after the second loaded round. A reload line
  gives the times from the press to the first round, to the last round and to the end of the reload; the
  time a reload spends on more than its rounds is the first plus the end less the last. The chamber time is
  the median of that time over the empty reloads less the median over the tactical reloads, both only of
  reloads that ended. It is never negative: ``chamber_seconds`` is null and ``chamber_reason`` says why,
  ``missing`` without both medians and ``negative`` when the empty reload spends less time outside its
  rounds than the tactical one (the game then has no separate chamber step to measure);
  ``chamber_reason`` is null when ``chamber_seconds`` has a value. ``interrupt`` gives the tries, how many
  stopped the reload (the shot came before the magazine was full again) and the median seconds from the
  press of fire to the shot; it is null when the weapon has no interrupt line.
- ``fire_control``: the fire-control test, null without its line. ``shots_in_line`` and ``teammate_hits``
  are the shots the puppet fired and the bullet hits it landed on its teammate while the teammate stood
  in the line of fire, summed over the tries; ``fired_when_clear`` is ``yes`` when every try fired once
  the teammate stepped aside, else ``no``. A gate that never fires would also give no blocked shots, so
  the clear phase shows that the teammate is what held the shot. ``in_line_commands`` is the number of
  commands of the blocked phases in which the teammate stood in the line (closer to it than the gate's
  radius), summed over the tries: a teammate that never reached the line also gives no blocked shots.
- ``magazines``: for each weapon with ``magazines`` lines (one per tactical reload, with the round counts
  of each magazine in the inventory before the press and at the end of the reload), the tries, the lowest
  clip at the press, the median seconds from the press to the first tick in a reload and to the end, the
  lists of each try, the rounds of the magazine each try loaded (``loaded_magazines``: the entry of the
  list before that, swapped for the clip at the press, gives the list after; null when none does) and
  ``chambered_round``: ``yes`` when the clip after the reload is above the loaded magazine in every try
  (a round stayed in the chamber), ``no`` when it is in none, ``mixed`` otherwise.
- ``next_magazine``: the rule of ``NEXT_MAGAZINE_RULES`` that explains every tactical reload of every
  weapon, or a null rule and the ``reason``: ``missing`` without lines, ``mixed`` when no rule explains
  them all, ``ambiguous`` when several do (full magazines fit every rule).
- ``steps``: one entry per ``step`` line, the end of one group of tries that measure one thing: its
  ``name`` (``STEP_NAMES``), its ``weapon`` (null for ``jump``, ``mantle`` and ``fire_control``), its
  ``status`` (``ok``,
  ``failed`` when a try failed, ``skipped`` when the step does not apply to the weapon), the ``reason`` of
  the first failure or of the skip (null without one), and the ``tries`` it did and the tries that
  ``failed``. The plugin runs each step on its own, so a failed step shows here and does not hide another.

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
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 11
STEP_NAMES = ("jump", "mantle", "reload_tactical", "reload_empty", "reload_interrupt", "wall", "fire_control")
STEP_STATUSES = ("failed", "ok", "skipped")
# The order of the steps in the document: by name, then weapon; the other fields only break ties.
_STEP_ORDER = ("name", "weapon", "status", "reason", "tries", "failed")
RELOAD_KINDS = ("empty", "tactical")
FIRE_MODES = ("auto", "semi")
WEAPON_CLASSES = ("lmg", "rifle", "shotgun", "smg", "sniper")
MAX_LINE = 512
MAX_HEIGHT = 1000.0
MAX_SECONDS = 600.0
MAX_COORD = 32768.0
MAX_CYCLE = 60.0
MAX_MAGAZINE = 1000
# The most magazines a magazines line lists in one inventory; the plugin logs no more than this.
MAX_INVENTORY = 8
NEXT_MAGAZINE_RULES = ("first", "fullest", "last")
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
    "reload": {"map", "uid", "weapon", "kind", "seconds", "clip_after", "full", "first", "last", "end", "ended"},
    "fire": {"map", "uid", "weapon", "magazine", "cycle", "mode", "shots"},
    "reload_round": {"map", "uid", "weapon", "seconds"},
    "interrupt": {"map", "uid", "weapon", "loaded", "stopped", "seconds"},
    "fire_control": {
        "map",
        "uid",
        "teammate",
        "commands",
        "shots_in_line",
        "teammate_hits",
        "clear_shots",
        "in_line",
    },
    "step": {"map", "uid", "name", "weapon", "status", "reason", "tries", "failed"},
    "magazines": {"map", "uid", "weapon", "clip_before", "clip_after", "start", "end", "before", "after"},
}
# Fields a line may leave out, with the value that the absence means. A plugin that writes no ``full``
# field only logs reloads that loaded a full magazine.
_DEFAULTS = {"reload": {"full": "1"}}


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


def _flag(fields: Mapping[str, str], key: str) -> bool:
    if fields[key] not in ("0", "1"):
        raise MeasureError(f"{key} must be 0 or 1: {fields[key]!r}")
    return fields[key] == "1"


def _overhead(fields: Mapping[str, str]) -> float:
    """The seconds a reload spends on more than loading its rounds: the first round plus the end less the last."""
    first, last, end = (_number(fields, key, MAX_SECONDS) for key in ("first", "last", "end"))
    if not first <= last <= end:
        raise MeasureError(f"a reload line needs first <= last <= end, got {first}, {last}, {end}")
    return first + end - last


def _inventory(fields: Mapping[str, str], key: str) -> list[int]:
    """The round counts of a magazine list such as ``30_29_17``; ``none`` is the empty list."""
    text = fields[key]
    if text == "none":
        return []
    parts = text.split("_")
    if len(parts) > MAX_INVENTORY or not all(part.isdigit() and len(part) <= 4 for part in parts):
        raise MeasureError(f"{key} is not a list of at most {MAX_INVENTORY} round counts: {text!r}")
    rounds = [int(part) for part in parts]
    if max(rounds) > MAX_MAGAZINE:
        raise MeasureError(f"{key} has a magazine of more than {MAX_MAGAZINE} rounds: {text!r}")
    return rounds


def loaded_magazines(before: list[int], after: list[int], clip_before: int) -> list[int]:
    """The indices into ``before`` of the magazines that a tactical reload may have loaded.

    The reload takes one magazine out of the inventory and puts the magazine from the gun, with
    ``clip_before`` rounds, back: so an index fits when ``before`` without it, plus ``clip_before``, holds
    the same round counts as ``after``. Several indices fit when they hold the same count.
    """
    wanted = sorted(after)
    return [i for i in range(len(before)) if sorted([*before[:i], *before[i + 1 :], clip_before]) == wanted]


def next_magazine_rules(before: list[int], indices: list[int]) -> set[str]:
    """The rules of ``NEXT_MAGAZINE_RULES`` under which a reload loads one of ``indices`` of ``before``."""
    rules: set[str] = set()
    for i in indices:
        if i == 0:
            rules.add("first")
        if i == len(before) - 1:
            rules.add("last")
        if before[i] == max(before):
            rules.add("fullest")
    return rules


@dataclass(frozen=True)
class _MagazineTry:
    """One ``magazines`` line: a tactical reload with the magazine inventory before and after it."""

    clip_before: int
    clip_after: int
    start: float | None
    end: float
    before: list[int]
    after: list[int]

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _MagazineTry:
        end = _number(fields, "end", MAX_SECONDS)
        start: float | None = _number(fields, "start", MAX_SECONDS) if fields["start"] != "-1" else None
        if start is not None and not 0.0 <= start <= end:
            raise MeasureError(f"start must be -1 or between 0 and end: {fields['start']!r}")
        return cls(
            clip_before=_rounds(fields, "clip_before", 0),
            clip_after=_rounds(fields, "clip_after", 0),
            start=start,
            end=end,
            before=_inventory(fields, "before"),
            after=_inventory(fields, "after"),
        )

    @property
    def indices(self) -> list[int]:
        return loaded_magazines(self.before, self.after, self.clip_before)

    @property
    def loaded(self) -> int | None:
        """The rounds in the magazine that the reload loaded, None when no magazine fits."""
        indices = self.indices
        return self.before[indices[0]] if indices else None


def _magazine_row(weapon: str, weapon_class: str, tries: list[_MagazineTry]) -> dict[str, object]:
    extras = {t.clip_after > t.loaded for t in tries if t.loaded is not None}
    starts = [t.start for t in tries if t.start is not None]
    return {
        "weapon": weapon,
        "class": weapon_class,
        "tries": len(tries),
        "lowest_clip_before": min(t.clip_before for t in tries),
        "start_seconds": round(statistics.median(starts), 4) if starts else None,
        "end_seconds": round(statistics.median(t.end for t in tries), 4),
        "before": [t.before for t in tries],
        "after": [t.after for t in tries],
        "loaded": [t.loaded for t in tries],
        "chambered_round": None if not extras else "mixed" if len(extras) > 1 else "yes" if True in extras else "no",
    }


def _next_magazine(tries: list[_MagazineTry]) -> dict[str, object]:
    """The one rule that explains every tactical reload, or None and why there is none."""
    if not tries:
        return {"rule": None, "reason": "missing", "tries": 0}
    rules = set(NEXT_MAGAZINE_RULES)
    for t in tries:
        rules &= next_magazine_rules(t.before, t.indices)
    if not rules:
        return {"rule": None, "reason": "mixed", "tries": len(tries)}
    if len(rules) > 1:
        return {"rule": None, "reason": "ambiguous", "tries": len(tries)}
    return {"rule": rules.pop(), "reason": None, "tries": len(tries)}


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
    for key, value in _DEFAULTS.get(kind, {}).items():
        fields.setdefault(key, value)
    if set(fields) != _FIELDS[kind]:
        raise MeasureError(f"a {kind} line needs the fields {sorted(_FIELDS[kind])}, got {sorted(fields)}")
    return kind, fields


def _step(fields: Mapping[str, str], classes: Mapping[str, str]) -> dict[str, object]:
    name, weapon, status, reason = (_name(fields, key) for key in ("name", "weapon", "status", "reason"))
    if name not in STEP_NAMES:
        raise MeasureError(f"unknown step {name!r}")
    if status not in STEP_STATUSES:
        raise MeasureError(f"a step status must be one of {STEP_STATUSES}, got {status!r}")
    if weapon != "none" and weapon not in classes:
        raise MeasureError(f"weapon {weapon!r} has no class in the class table")
    tries = _rounds(fields, "tries", 0)
    failed = _rounds(fields, "failed", 0)
    if failed > tries:
        raise MeasureError(f"step {name!r} failed {failed} of {tries} tries")
    return {
        "name": name,
        "weapon": None if weapon == "none" else weapon,
        "status": status,
        "reason": None if reason == "none" else reason,
        "tries": tries,
        "failed": failed,
    }


def check_classes(classes: Mapping[str, str]) -> None:
    for weapon, name in classes.items():
        if name not in WEAPON_CLASSES:
            raise MeasureError(f"weapon {weapon!r} has class {name!r}; the classes are {list(WEAPON_CLASSES)}")


@dataclass
class _Weapons:
    """The weapon lines read so far, keyed by weapon (and by reload kind where the kind matters)."""

    reloads: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    capacities: dict[tuple[str, str], int] = field(default_factory=dict)
    cycles: dict[str, list[float]] = field(default_factory=dict)
    magazines: dict[tuple[str, str], int] = field(default_factory=dict)
    modes: dict[str, str] = field(default_factory=dict)
    rounds: dict[str, list[float]] = field(default_factory=dict)
    firsts: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    overheads: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    interrupts: dict[str, list[tuple[bool, float]]] = field(default_factory=dict)

    def add(self, kind: str, weapon: str, fields: Mapping[str, str]) -> None:
        if kind == "reload":
            reload_kind = fields["kind"]
            if reload_kind not in RELOAD_KINDS:
                raise MeasureError(f"kind must be one of {list(RELOAD_KINDS)}: {reload_kind!r}")
            key = (weapon, reload_kind)
            clip_after = _rounds(fields, "clip_after", 0)
            if _flag(fields, "full"):
                _same(self.capacities, key, clip_after, "clip_after values")
            self.reloads.setdefault(key, []).append(_number(fields, "seconds", MAX_SECONDS))
            self.firsts.setdefault(key, []).append(_number(fields, "first", MAX_SECONDS))
            overhead = _overhead(fields)
            if _flag(fields, "ended"):
                self.overheads.setdefault(key, []).append(overhead)
        elif kind == "interrupt":
            _rounds(fields, "loaded", 0)
            stopped = _flag(fields, "stopped")
            self.interrupts.setdefault(weapon, []).append((stopped, _positive(fields, "seconds", MAX_SECONDS)))
        elif kind == "reload_round":
            self.rounds.setdefault(weapon, []).append(_positive(fields, "seconds", MAX_CYCLE))
        else:
            _same(self.magazines, (weapon, "fire"), _rounds(fields, "magazine", 1), "magazines")
            mode = fields["mode"]
            if mode not in FIRE_MODES:
                raise MeasureError(f"mode must be one of {list(FIRE_MODES)}: {mode!r}")
            if self.modes.setdefault(weapon, mode) != mode:
                raise MeasureError(f"weapon {weapon!r} gave fire modes of {self.modes[weapon]} and {mode}")
            _rounds(fields, "shots", 1)
            self.cycles.setdefault(weapon, []).append(_positive(fields, "cycle", MAX_CYCLE))

    def _median(self, table: Mapping[tuple[str, str], list[float]], key: tuple[str, str]) -> float | None:
        return statistics.median(table[key]) if key in table else None

    def chamber(self, weapon: str) -> tuple[float | None, str | None]:
        """The chamber seconds of ``weapon``, or None and the reason it has none."""
        empty = self._median(self.overheads, (weapon, "empty"))
        tactical = self._median(self.overheads, (weapon, "tactical"))
        if empty is None or tactical is None:
            return None, "missing"
        seconds = round(empty - tactical, 4)
        if seconds < 0.0:
            return None, "negative"
        return seconds, None

    def interrupt(self, weapon: str) -> dict[str, object] | None:
        tries = self.interrupts.get(weapon)
        if not tries:
            return None
        return {
            "tries": len(tries),
            "stopped": sum(stopped for stopped, _ in tries),
            "seconds": statistics.median(seconds for _, seconds in tries),
        }

    def round_by_round(self, weapon: str, classes: Mapping[str, str]) -> dict[str, object]:
        chamber, reason = self.chamber(weapon)
        return {
            "weapon": weapon,
            "class": classes[weapon],
            "first_round_seconds": self._median(self.firsts, (weapon, "tactical")),
            "round_seconds": statistics.median(self.rounds[weapon]),
            "chamber_seconds": chamber,
            "chamber_reason": reason,
            "interrupt": self.interrupt(weapon),
        }


def read_measurements(lines: Iterable[str], classes: Mapping[str, str]) -> dict[str, object]:
    """The measurement document of the lines. ``classes`` maps a weapon classname to its weapon class."""
    check_classes(classes)
    maps: set[str] = set()
    apexes: list[float] = []
    mantle: dict[str, list[tuple[float, bool]]] = {}
    weapons = _Weapons()
    controls: list[tuple[int, int, int, int]] = []
    steps: list[dict[str, object]] = []
    magazines: dict[str, list[_MagazineTry]] = {}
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
            on_ground = _flag(fields, "on_ground")
            height = _number(fields, "height", MAX_HEIGHT)
            x0, _, z0, x1, _, z1 = (_coord(fields, key) for key in _POSITION)
            cleared = mantle_cleared(height, (x0, z0), (x1, z1), on_ground)
            mantle.setdefault(_name(fields, "variant"), []).append((height, cleared))
        elif kind == "fire_control":
            _number(fields, "teammate", 1e10)
            _rounds(fields, "commands", 1)
            blocked, hits, clear, in_line = (
                _rounds(fields, key, 0) for key in ("shots_in_line", "teammate_hits", "clear_shots", "in_line")
            )
            controls.append((blocked, hits, clear, in_line))
        elif kind == "step":
            steps.append(_step(fields, classes))
        else:
            weapon = _name(fields, "weapon")
            if weapon not in classes:
                raise MeasureError(f"weapon {weapon!r} has no class in the class table")
            if kind == "magazines":
                magazines.setdefault(weapon, []).append(_MagazineTry.read(fields))
            else:
                weapons.add(kind, weapon, fields)
    if len(maps) > 1:
        raise MeasureError(f"the lines come from several maps: {sorted(maps)}")

    def by_class[T](table: Mapping[str, T]) -> list[tuple[str, T]]:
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
                "clip_after": weapons.capacities.get((weapon, reload_kind)),
                "tries": len(times),
            }
            for (weapon, reload_kind), times in sorted(
                weapons.reloads.items(), key=lambda item: (classes[item[0][0]], item[0][0], item[0][1])
            )
        ],
        "fire": [
            {
                "weapon": weapon,
                "class": classes[weapon],
                "cycle_seconds": statistics.median(times),
                "magazine": weapons.magazines[(weapon, "fire")],
                "mode": weapons.modes[weapon],
                "tries": len(times),
            }
            for weapon, times in by_class(weapons.cycles)
        ],
        "reload_round": [
            {"weapon": weapon, "class": classes[weapon], "seconds": statistics.median(times), "tries": len(times)}
            for weapon, times in by_class(weapons.rounds)
        ],
        "round_by_round": [weapons.round_by_round(weapon, classes) for weapon, _ in by_class(weapons.rounds)],
        "fire_control": None
        if not controls
        else {
            "tries": len(controls),
            "shots_in_line": sum(c[0] for c in controls),
            "teammate_hits": sum(c[1] for c in controls),
            "fired_when_clear": "yes" if all(c[2] > 0 for c in controls) else "no",
            "in_line_commands": sum(c[3] for c in controls),
        },
        "magazines": [_magazine_row(weapon, classes[weapon], tries) for weapon, tries in by_class(magazines)],
        "next_magazine": _next_magazine([t for _, tries in sorted(magazines.items()) for t in tries]),
        "steps": sorted(steps, key=lambda s: tuple("" if s[key] is None else str(s[key]) for key in _STEP_ORDER)),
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
