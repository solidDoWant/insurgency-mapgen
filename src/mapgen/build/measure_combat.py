"""The combat rule lines of a measurement run: hit slow-down, spawn protection and the ``bot_damage`` factor.

The plugin's combat tries (``docs/dev/puppet-protocol.md``, "Measurement lines") log the kinds of ``FIELDS``.
Times are in game seconds and speeds in units per second.

- ``hit_slow_tick``: the speed of a runner at one command after it was hit, ``seconds`` after the hit, and
  ``modifier``, the game's own factor on its speed (-1 when the plugin cannot read it).
- ``hit_slow``: the end of that attempt: the runner's ``gait``, the planned ``case``, the hit groups that the
  first and the second bullet met (``traced``, ``second``; 0 for none), when the second one hit
  (``second_at``) and ``top``, the highest speed before the hit. It belongs to the ticks of its ``try`` and
  ``attempt``.
- ``spawn_protection``: one bullet at a victim ``shot`` seconds after its spawn; ``acted`` is when the victim
  fired or threw before it (-1 for not), ``pellets`` the pellets that met the victim and ``lost`` its loss.
- ``bot_damage_victim``, ``bot_damage`` and ``bot_damage_try``: who the victim of a try is, each hit of a stock
  bot on it, and the pellets that met it in the whole try.

``sections`` gives these parts of the document, each only when the run logged its lines:

- ``hit_slow``: one row per weapon, gait, case and armour. An attempt whose bullet met another hit group than
  the planned one counts only in ``mismatches``, and one of a runner that did not move only in ``stuck``.
  ``lowest`` is the lowest speed after the hit as a share of
  ``top`` and ``back`` the time of the last command below ``BACK_SHARE`` of ``top`` (0 when there is none,
  null when the runner was still slow at the end). ``modifier_lowest`` and ``modifier_back`` say the same of
  the game's factor, which has no noise from the runner's own steps.
- ``spawn_protection``: one row per weapon and case. ``hurt`` is over the tries whose bullet met the victim;
  the others count only in ``misses``, because a miss says nothing about the protection.
- ``bot_damage``: one row per weapon, hit group and value of the factor, with the health lost per hit.
  ``bot_damage_values`` gives the pellets and hits at each value over its ``tries``. ``not_held`` counts the tries
  in which the game held another value; no hit line says which try it is from, so such a value has no
  ``bot_damage`` rows. ``bot_damage_victim`` gives whether the victim
  was a real client and whether the game counted it as a bot. The game leaves the factor out for a bot, so
  rows with ``is_bot`` other than ``no`` say nothing about it.

The medians are over the counted tries. The rows are sorted, so the same lines give the same bytes. The reader
works on already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mapgen.stats import median

STEPS = ("hit_slow", "spawn_protection", "bot_damage")
_COMMON = ("map", "uid")
FIELDS: dict[str, frozenset[str]] = {
    "hit_slow_tick": frozenset({*_COMMON, "try", "attempt", "seconds", "speed", "modifier"}),
    "hit_slow": frozenset(
        {
            *_COMMON,
            *("weapon", "gait", "case", "armour", "try", "attempt"),
            *("traced", "second", "second_at", "top", "lost"),
        }
    ),
    "spawn_protection": frozenset(
        {*_COMMON, "weapon", "case", "planned", "shot", "acted", "in_zone", "protected", "pellets", "lost"}
    ),
    "bot_damage_victim": frozenset({*_COMMON, "victim", "client", "is_bot", "flags"}),
    "bot_damage": frozenset({*_COMMON, "value", "weapon", "hitgroup", "lost"}),
    "bot_damage_try": frozenset({*_COMMON, "value", "set", "seconds", "pellets", "hits"}),
}
KINDS = tuple(FIELDS)
GAITS = ("crouch", "run", "sprint")
# The game's hit groups by number, and the ones that each hit_slow case plans for its first bullet.
HIT_GROUPS = {1: "head", 2: "chest", 3: "stomach", 4: "leftarm", 5: "rightarm", 6: "leftleg", 7: "rightleg"}
_ARMS = (4, 5)
_LEGS = (6, 7)
CASES: dict[str, tuple[int, ...]] = {
    "head": (1,),
    "chest": (2,),
    "stomach": (3,),
    "arm": _ARMS,
    "leg": _LEGS,
    "leg_arm": _LEGS,
    "chest_armour": (2,),
}
# The case with a second bullet, at an arm.
SECOND_CASE = "leg_arm"
PROTECTION_CASES = ("early", "fired_early", "fired_late", "late", "outside", "thrown", "wave")
# A runner is back at its top speed from this share of it on: its speed changes a little with each step.
BACK_SHARE = 0.95
# The game's factor is back at 1 from here on; the line rounds it to 4 decimals.
BACK_MODIFIER = 0.999
MAX_SECONDS = 600.0
MAX_SPEED = 2000.0
MAX_COUNT = 1_000_000


class CombatError(ValueError):
    """A combat rule line that is not valid."""


def _number(fields: Mapping[str, str], key: str, high: float, *, unset: bool = False) -> float:
    """A number from 0 to ``high``; with ``unset``, -1 too."""
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise CombatError(f"{key} is not a number: {fields[key]!r}") from exc
    if unset and value == -1.0:
        return value
    if not math.isfinite(value) or not 0.0 <= value <= high:
        raise CombatError(f"{key} must be from 0 to {high}{' or -1' if unset else ''}: {fields[key]!r}")
    return value


def _count(fields: Mapping[str, str], key: str) -> int:
    text = fields[key]
    if not (text.isascii() and text.isdigit()) or int(text) > MAX_COUNT:
        raise CombatError(f"{key} must be a whole number from 0 to {MAX_COUNT}: {text!r}")
    return int(text)


def _flag(fields: Mapping[str, str], key: str) -> bool:
    if fields[key] not in ("0", "1"):
        raise CombatError(f"{key} must be 0 or 1: {fields[key]!r}")
    return fields[key] == "1"


def _one_of(fields: Mapping[str, str], key: str, names: Sequence[str]) -> str:
    if fields[key] not in names:
        raise CombatError(f"{key} must be one of {sorted(names)}: {fields[key]!r}")
    return fields[key]


def _name(fields: Mapping[str, str], key: str) -> str:
    if not fields[key]:
        raise CombatError(f"{key} is empty")
    return fields[key]


def _yes_no(flags: Sequence[bool]) -> str | None:
    """``yes`` when all are true, ``no`` when none is, ``mixed`` otherwise; None without any."""
    if not flags:
        return None
    return "yes" if all(flags) else "no" if not any(flags) else "mixed"


@dataclass(frozen=True)
class _Tick:
    seconds: float
    speed: float
    # None when the plugin could not read it.
    modifier: float | None


def _back(points: Sequence[tuple[float, float]], level: float) -> float | None:
    """The time of the last point below ``level``: 0 without one, None when the last point is below it."""
    below = [seconds for seconds, value in points if value < level]
    if not below:
        return 0.0
    return None if points[-1][1] < level else below[-1]


@dataclass(frozen=True)
class _SlowTry:
    top: float
    lost: int
    second_at: float | None
    ticks: tuple[_Tick, ...]

    def lowest(self) -> float:
        return min(tick.speed for tick in self.ticks) / self.top

    def back(self) -> float | None:
        return _back([(tick.seconds, tick.speed) for tick in self.ticks], BACK_SHARE * self.top)

    def modifiers(self) -> list[tuple[float, float]]:
        return [(tick.seconds, tick.modifier) for tick in self.ticks if tick.modifier is not None]


def _median(values: Sequence[float | None], digits: int) -> float | None:
    """The median of ``values``; None without any, or when one of them is None."""
    known = [value for value in values if value is not None]
    middle = median(known) if known and len(known) == len(values) else None
    return None if middle is None else round(middle, digits)


def _slow_row(
    key: tuple[str, str, str, str], tries: Sequence[_SlowTry], mismatches: int, stuck: int
) -> dict[str, object]:
    weapon, gait, case, armour = key
    modifiers = [t.modifiers() for t in tries]
    row: dict[str, object] = {
        "weapon": weapon,
        "gait": gait,
        "case": case,
        "armour": armour,
        "tries": len(tries),
        "mismatches": mismatches,
        "stuck": stuck,
        "top": _median([t.top for t in tries], 1),
        "lost": _median([t.lost for t in tries], 1),
        "lowest": _median([t.lowest() for t in tries], 3),
        "back": _median([t.back() for t in tries], 3),
        "modifier_lowest": _median([min((m for _, m in points), default=None) for points in modifiers], 3),
        "modifier_back": _median([_back(points, BACK_MODIFIER) if points else None for points in modifiers], 3),
    }
    if case == SECOND_CASE:
        row["second_at"] = _median([t.second_at for t in tries], 3)
    return row


@dataclass(frozen=True)
class _Shot:
    planned: float
    shot: float
    acted: float | None
    in_zone: bool
    protected: bool
    pellets: int
    lost: int


def _shot_row(key: tuple[str, str], shots: Sequence[_Shot]) -> dict[str, object]:
    met = [s for s in shots if s.pellets > 0]
    acted = [s.acted for s in met]
    return {
        "weapon": key[0],
        "case": key[1],
        "planned": _median([s.planned for s in shots], 1),
        "tries": len(met),
        "misses": len(shots) - len(met),
        "shot": _median([s.shot for s in met], 3),
        "acted": _median(acted, 3),
        "in_zone": _yes_no([s.in_zone for s in met]),
        "protected": _yes_no([s.protected for s in met]),
        "hurt": _yes_no([s.lost > 0 for s in met]),
        "lost": _median([s.lost for s in met], 1),
    }


@dataclass
class Combat:
    """The combat rule lines read so far."""

    # The ticks of each running attempt, by puppet, try and attempt, until its hit_slow line.
    ticks: dict[tuple[str, int, int], list[_Tick]] = field(default_factory=dict)
    slow: dict[tuple[str, str, str, str], list[_SlowTry]] = field(default_factory=dict)
    mismatches: dict[tuple[str, str, str, str], int] = field(default_factory=dict)
    stuck: dict[tuple[str, str, str, str], int] = field(default_factory=dict)
    shots: dict[tuple[str, str], list[_Shot]] = field(default_factory=dict)
    victims: list[tuple[bool, bool]] = field(default_factory=list)
    hits: dict[tuple[str, str, float], list[int]] = field(default_factory=dict)
    values: dict[float, list[tuple[int, int]]] = field(default_factory=dict)
    not_held: dict[float, int] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind not in FIELDS:
            raise CombatError(f"a combat kind must be one of {list(KINDS)}: {kind!r}")
        if set(fields) != FIELDS[kind]:
            raise CombatError(f"a {kind} line needs the fields {sorted(FIELDS[kind])}, got {sorted(fields)}")
        if kind == "hit_slow_tick":
            self._add_tick(fields)
        elif kind == "hit_slow":
            self._add_slow(fields)
        elif kind == "spawn_protection":
            self._add_shot(fields)
        elif kind == "bot_damage_victim":
            self.victims.append((_flag(fields, "client"), _flag(fields, "is_bot")))
        elif kind == "bot_damage":
            group = HIT_GROUPS.get(_count(fields, "hitgroup"), "other")
            hit = (_name(fields, "weapon"), group, _number(fields, "value", 1000.0))
            self.hits.setdefault(hit, []).append(_count(fields, "lost"))
        else:
            value, held = _number(fields, "value", 1000.0), _number(fields, "set", 1000.0)
            counts = (_count(fields, "pellets"), _count(fields, "hits"))
            tries = self.values.setdefault(value, [])
            if value == held:
                tries.append(counts)
            else:
                self.not_held[value] = self.not_held.get(value, 0) + 1

    def _add_tick(self, fields: Mapping[str, str]) -> None:
        modifier = _number(fields, "modifier", 1000.0, unset=True)
        tick = _Tick(
            _number(fields, "seconds", MAX_SECONDS),
            _number(fields, "speed", MAX_SPEED),
            None if modifier < 0.0 else modifier,
        )
        ticks = self.ticks.setdefault((fields["uid"], _count(fields, "try"), _count(fields, "attempt")), [])
        if ticks and tick.seconds <= ticks[-1].seconds:
            # A round that ended in the attempt plays it again; the ticks before belong to the lost one.
            ticks.clear()
        ticks.append(tick)

    def _add_slow(self, fields: Mapping[str, str]) -> None:
        case = _one_of(fields, "case", tuple(CASES))
        key = (_name(fields, "weapon"), _one_of(fields, "gait", GAITS), case, _name(fields, "armour"))
        attempt = (fields["uid"], _count(fields, "try"), _count(fields, "attempt"))
        ticks = self.ticks.pop(attempt, [])
        top = _number(fields, "top", MAX_SPEED)
        second_at = _number(fields, "second_at", MAX_SECONDS, unset=True)
        if not ticks:
            raise CombatError(f"a hit_slow line has no speed after the hit: try {attempt[1]}")
        met = _count(fields, "traced") in CASES[case]
        if case == SECOND_CASE:
            met = met and _count(fields, "second") in _ARMS
        self.slow.setdefault(key, [])
        self.mismatches.setdefault(key, 0)
        self.stuck.setdefault(key, 0)
        if top <= 0.0:
            self.stuck[key] += 1
            return
        if not met:
            self.mismatches[key] += 1
            return
        lost = _count(fields, "lost")
        self.slow[key].append(_SlowTry(top, lost, None if second_at < 0.0 else second_at, tuple(ticks)))

    def _add_shot(self, fields: Mapping[str, str]) -> None:
        acted = _number(fields, "acted", MAX_SECONDS, unset=True)
        shot = _Shot(
            planned=_number(fields, "planned", MAX_SECONDS),
            shot=_number(fields, "shot", MAX_SECONDS),
            acted=None if acted < 0.0 else acted,
            in_zone=_flag(fields, "in_zone"),
            protected=_flag(fields, "protected"),
            pellets=_count(fields, "pellets"),
            lost=_count(fields, "lost"),
        )
        if shot.lost > 0 and shot.pellets == 0:
            raise CombatError("a spawn_protection shot took health and met nobody")
        self.shots.setdefault((_name(fields, "weapon"), _one_of(fields, "case", PROTECTION_CASES)), []).append(shot)

    def sections(self) -> dict[str, object]:
        """The parts of the document that the run logged lines for."""
        out: dict[str, object] = {}
        if self.slow:
            out["hit_slow"] = [
                _slow_row(key, tries, self.mismatches[key], self.stuck[key]) for key, tries in sorted(self.slow.items())
            ]
        if self.shots:
            out["spawn_protection"] = [_shot_row(key, shots) for key, shots in sorted(self.shots.items())]
        if self.victims:
            out["bot_damage_victim"] = {
                "tries": len(self.victims),
                "client": _yes_no([client for client, _ in self.victims]),
                "is_bot": _yes_no([is_bot for _, is_bot in self.victims]),
            }
        if self.values:
            out["bot_damage_values"] = [
                {
                    "value": value,
                    "tries": len(tries),
                    "not_held": self.not_held.get(value, 0),
                    "pellets": sum(p for p, _ in tries),
                    "hits": sum(h for _, h in tries),
                }
                for value, tries in sorted(self.values.items())
            ]
            out["bot_damage"] = [
                {
                    "weapon": weapon,
                    "hitgroup": group,
                    "value": value,
                    "hits": len(lost),
                    "lost": _median(lost, 1),
                    "lost_least": min(lost),
                    "lost_most": max(lost),
                }
                for (weapon, group, value), lost in sorted(self.hits.items())
                if value not in self.not_held
            ]
        return out
