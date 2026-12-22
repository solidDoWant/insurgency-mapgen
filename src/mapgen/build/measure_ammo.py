"""The ammunition lines of a measurement run: full guns, dry reloads, kit reserves, held loads and pickups.

The plugin's ammunition tries (``docs/dev/puppet-protocol.md``, "Measurement lines") each log one
``mapgen_puppet measure`` line of one kind of ``KINDS``, except an ``ammo_dry`` try, which logs an ``ammo_dry`` and
an ``ammo_reload`` line. Every line gives the clip and the chambered-round flag together: the clip leaves out the
round in the chamber, so neither says alone what a gun holds. A flag is 0, 1, or -1 for a weapon that has none.
A time is in game seconds and is -1 when the thing did not happen.

- ``ammo_dry``: a full gun was fired until the clip and the chamber were empty. ``magazine`` is the size the
  weapon gives, ``shots`` the rounds that left the gun, and ``clip_start``, ``chambered_start``, ``clip_end`` and
  ``chambered_end`` the gun before the first shot and after the last.
- ``ammo_reload``: the reload of that dry gun. ``seconds`` runs from the reload press to the end of the reload and
  ``ready`` to the gun being able to fire.
- ``ammo_hold``: the puppet reloaded a dry gun and held the trigger, from the reload press (``press=start``) or from
  the moment the gun was full (``press=full``), until the first shot. ``last`` (the last round in), ``hold`` (the
  fire press), ``end`` (the end of the reload) and ``shot`` run from the reload press. ``loaded`` is the number of
  rounds that went in, the one in the chamber too, ``clip_shot`` and ``chambered_shot`` the gun after the shot. A
  press that stops the load before a round is in leaves an empty gun: that line has no shot, and gives the empty gun.
- ``ammo_spares``: the puppet bought the ``vest`` and the gun and resupplied. The ``_given`` values are those of the
  hand-out, the others those of the drawn gun. ``worn`` is the number of gear items the puppet wore.
- ``ammo_pickup``: the puppet picked up ``weapon`` with only full magazines of ``carried`` in its inventory, and
  pressed reload. ``loaded`` is 1 when the clip rose. ``magazines_before`` and ``magazines_after`` are the rounds of
  each magazine of the ammo type of ``weapon``.

``rows`` gives one list of rows per kind, sorted by the row's key. A row gives, for each number, its value in every
try in log order (null for a value of -1) and the median over the tries that have one. An ``ammo_hold`` row also
gives ``after_last``, the seconds from the last round in to the shot. The reader works on already parsed
``key=value`` fields; ``mapgen.build.measure`` parses the lines.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from mapgen.stats import median

# The steps of the plugin; an ammo_dry step also logs the ammo_reload lines.
STEPS = ("ammo_dry", "ammo_hold", "ammo_spares", "ammo_pickup")
KINDS = ("ammo_dry", "ammo_reload", "ammo_hold", "ammo_spares", "ammo_pickup")
PRESSES = ("full", "start")
# What a magazine list says when it holds no magazine, or when the plugin could not read it.
NO_MAGAZINES = "none"
UNREADABLE = "unreadable"
_COMMON = frozenset({"map", "uid", "weapon"})
# The fields that, with the weapon, name a row.
_KEYS: dict[str, tuple[str, ...]] = {"ammo_hold": ("press",), "ammo_spares": ("vest",), "ammo_pickup": ("carried",)}
# The numbers of each kind: whole counts, flags with -1 for none, and times.
_COUNTS: dict[str, tuple[str, ...]] = {
    "ammo_dry": ("magazine", "clip_start", "shots", "clip_end"),
    "ammo_reload": ("clip_before", "clip_after"),
    "ammo_hold": ("magazine", "loaded", "clip_shot"),
    "ammo_spares": ("worn", "magazine", "clip_given", "reserve_given", "clip", "reserve"),
    "ammo_pickup": ("clip_before", "reserve_before", "clip_after"),
}
_CHAMBERS: dict[str, tuple[str, ...]] = {
    "ammo_dry": ("chambered_start", "chambered_end"),
    "ammo_reload": ("chambered_before", "chambered_after"),
    "ammo_hold": ("chambered_shot",),
    "ammo_spares": ("chambered_given", "chambered"),
    "ammo_pickup": ("chambered_before", "chambered_after"),
}
_TIMES: dict[str, tuple[str, ...]] = {
    "ammo_reload": ("seconds", "ready"),
    "ammo_hold": ("last", "hold", "end", "shot"),
}
_LISTS: dict[str, tuple[str, ...]] = {"ammo_pickup": ("magazines_before", "magazines_after")}
_FLAGS: dict[str, tuple[str, ...]] = {"ammo_pickup": ("loaded",)}
FIELDS: dict[str, frozenset[str]] = {
    kind: _COMMON.union(*(table.get(kind, ()) for table in (_KEYS, _COUNTS, _CHAMBERS, _TIMES, _LISTS, _FLAGS)))
    for kind in KINDS
}
# The longest time a line may give: the plugin watches a reload for 15 s.
MAX_SECONDS = 60.0
MAX_ROUNDS = 1000
# The most magazines the plugin lists for one ammo type.
MAX_MAGAZINES = 8


class AmmoError(ValueError):
    """An ammunition line that is not valid."""


def _count(name: str, text: str) -> int:
    if not text.isascii() or not text.isdigit() or len(text) > 4 or int(text) > MAX_ROUNDS:
        raise AmmoError(f"{name} must be a whole number from 0 to {MAX_ROUNDS}: {text!r}")
    return int(text)


def _chamber(name: str, text: str) -> int | None:
    if text not in ("-1", "0", "1"):
        raise AmmoError(f"{name} must be 0, 1 or -1: {text!r}")
    return None if text == "-1" else int(text)


def _seconds(name: str, text: str) -> float | None:
    try:
        value = float(text)
    except ValueError as exc:
        raise AmmoError(f"{name} is not a number: {text!r}") from exc
    if value == -1.0:
        return None
    if not math.isfinite(value) or not 0.0 <= value <= MAX_SECONDS:
        raise AmmoError(f"{name} must be from 0 to {MAX_SECONDS} or -1: {text!r}")
    return value


def _magazines(name: str, text: str) -> list[int] | None:
    """The rounds of each magazine; None for a list the plugin could not read."""
    if text == UNREADABLE:
        return None
    if text == NO_MAGAZINES:
        return []
    parts = text.split("_")
    if len(parts) > MAX_MAGAZINES:
        raise AmmoError(f"{name} lists more than {MAX_MAGAZINES} magazines: {text!r}")
    return [_count(name, part) for part in parts]


@dataclass
class Ammo:
    """The ammunition lines read so far, by kind and row key."""

    numbers: dict[str, dict[tuple[str, ...], list[dict[str, float | None]]]] = field(
        default_factory=lambda: {kind: {} for kind in KINDS}
    )
    lists: dict[tuple[str, ...], list[dict[str, list[int] | None]]] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind not in KINDS:
            raise AmmoError(f"an ammunition kind must be one of {list(KINDS)}: {kind!r}")
        if set(fields) != FIELDS[kind]:
            raise AmmoError(f"a {kind} line needs the fields {sorted(FIELDS[kind])}, got {sorted(fields)}")
        key = tuple(fields[name] for name in ("weapon", *_KEYS.get(kind, ())))
        if kind == "ammo_hold" and fields["press"] not in PRESSES:
            raise AmmoError(f"press must be one of {list(PRESSES)}: {fields['press']!r}")
        values: dict[str, float | None] = {}
        for name in _FLAGS.get(kind, ()):
            if fields[name] not in ("0", "1"):
                raise AmmoError(f"{name} must be 0 or 1: {fields[name]!r}")
            values[name] = int(fields[name])
        values |= {name: _count(name, fields[name]) for name in _COUNTS[kind]}
        values |= {name: _chamber(name, fields[name]) for name in _CHAMBERS[kind]}
        values |= {name: _seconds(name, fields[name]) for name in _TIMES.get(kind, ())}
        if kind == "ammo_hold":
            last, shot = values["last"], values["shot"]
            if shot is None and (values["end"] is None or values["clip_shot"] or values["chambered_shot"]):
                raise AmmoError("an ammo_hold line without a shot must give the end of the load and an empty gun")
            # A shot before the last round went in ended the load, so its time after that round is negative.
            values["after_last"] = None if last is None or shot is None else round(shot - last, 3)
        if kind in _LISTS:
            self.lists.setdefault(key, []).append({name: _magazines(name, fields[name]) for name in _LISTS[kind]})
        self.numbers[kind].setdefault(key, []).append(values)

    def rows(self, kind: str) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for key, tries in sorted(self.numbers[kind].items()):
            row: dict[str, object] = dict(zip(("weapon", *_KEYS.get(kind, ())), key, strict=True))
            row["tries"] = len(tries)
            for name in tries[0]:
                values = [one[name] for one in tries]
                row[name] = {"values": values, "median": median(v for v in values if v is not None)}
            for name in _LISTS.get(kind, ()):
                row[name] = [one[name] for one in self.lists[key]]
            out.append(row)
        return out

    def sections(self) -> dict[str, object]:
        """The rows of each kind that has at least one line."""
        return {kind: self.rows(kind) for kind in KINDS if self.numbers[kind]}
