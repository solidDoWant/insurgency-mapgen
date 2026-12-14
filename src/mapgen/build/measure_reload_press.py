"""The reload-press lines of a measurement run: another input during a reload, a throw or a reload in a sprint.

The plugin's reload-press tries (``docs/dev/puppet-protocol.md``, "Measurement lines") each log one
``mapgen_puppet measure`` line of one of four kinds (``KINDS``). A time is in game seconds and is -1 when
the thing did not happen within the try's watch; a speed is the horizontal speed in units per second.

- ``reload_fire``: the puppet pressed reload with a magazine short of full, then ``planned`` seconds
  later (``delay``, as run) pressed fire and held it. ``in_reload`` is 1 when the weapon was reloading at
  the fire press, ``shot`` the seconds from the fire press to the first shot, ``ended`` 1 when the
  reload finished before the shot, ``reload`` the seconds from the reload press to the end of the reload
  and ``clip_after`` the magazine at the end of the try.
- ``reload_throw``: the puppet also owned the throwable ``grenade``. It pressed reload, then ``planned``
  seconds later switched to the throwable and pressed fire. ``active`` and ``thrown`` are the seconds
  from the switch press to the throwable being in hand and to the throw; ``ended`` is 1 when the reload
  finished before the throwable was in hand.
- ``sprint_throw``: the puppet sprinted with the throwable ``weapon`` in hand, then pressed fire while
  still sprinting. ``thrown`` is the seconds from the press to the throw; ``speed_press``, ``speed_low``
  (the lowest from the press to the throw), ``speed_throw`` (at the throw, -1 without one) and
  ``speed_after`` (a fixed time after the throw, -1 without one).
- ``sprint_reload``: the puppet sprinted with a magazine short of full and pressed reload while still
  sprinting. ``start`` and ``reload`` are the seconds from the press to the start and to the end of the
  reload; ``speed_press``, ``speed_low`` (the lowest until the reload ended) and ``speed_end``.

``rows`` gives one list of rows per kind, sorted by the row's key, so the same lines give the same bytes.
A ``reload_throw`` row names the ``outcome`` of each try: ``not_in_reload`` (the weapon was no longer
reloading at the switch press, so the try says nothing about a reload), ``refused`` (the throwable never
came to hand), ``waited`` (it came to hand after the reload finished) or ``cancelled`` (it came to hand
and the reload had not finished); the row's ``outcome`` is the one of all its tries, or ``mixed``. A median is
over the tries in which the thing happened, and null without one. The reader works on already parsed
``key=value`` fields; ``mapgen.build.measure`` parses the lines.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

KINDS = ("reload_fire", "reload_throw", "sprint_throw", "sprint_reload")
_COMMON = ("map", "uid", "weapon")
FIELDS: dict[str, frozenset[str]] = {
    "reload_fire": frozenset({*_COMMON, "planned", "delay", "in_reload", "shot", "ended", "reload", "clip_after"}),
    "reload_throw": frozenset(
        {*_COMMON, "grenade", "planned", "delay", "in_reload", "active", "thrown", "ended", "clip_after"}
    ),
    "sprint_throw": frozenset({*_COMMON, "speed_press", "thrown", "speed_low", "speed_throw", "speed_after"}),
    "sprint_reload": frozenset({*_COMMON, "speed_press", "start", "reload", "speed_low", "speed_end"}),
}
OUTCOMES = ("cancelled", "not_in_reload", "refused", "waited")
# The longest time a line may give: the plugin watches a try for a few seconds.
MAX_SECONDS = 60.0
# The fastest a player moves on the ground, with room to spare.
MAX_SPEED = 2000.0
MAX_CLIP = 1000


class ReloadPressError(ValueError):
    """A reload-press line that is not valid."""


def _number(fields: Mapping[str, str], key: str, high: float, *, unset: bool = False) -> float:
    """A number from 0 to ``high``; with ``unset``, -1 too, which the reader turns into ``-1.0``."""
    text = fields[key]
    try:
        value = float(text)
    except ValueError as exc:
        raise ReloadPressError(f"{key} is not a number: {text!r}") from exc
    if unset and value == -1.0:
        return -1.0
    if not math.isfinite(value) or not 0.0 <= value <= high:
        raise ReloadPressError(f"{key} must be from 0 to {high}{' or -1' if unset else ''}: {text!r}")
    return value


def _flag(fields: Mapping[str, str], key: str) -> bool:
    if fields[key] not in ("0", "1"):
        raise ReloadPressError(f"{key} must be 0 or 1: {fields[key]!r}")
    return fields[key] == "1"


def _clip(fields: Mapping[str, str]) -> int:
    text = fields["clip_after"]
    if not text.lstrip("-").isdigit() or not -1 <= int(text) <= MAX_CLIP:
        raise ReloadPressError(f"clip_after must be a whole number from -1 to {MAX_CLIP}: {text!r}")
    return int(text)


def _name(fields: Mapping[str, str], key: str) -> str:
    if not fields[key]:
        raise ReloadPressError(f"{key} is empty")
    return fields[key]


def _median(values: list[float]) -> float | None:
    """The median of the values that are set (not -1), or None without one."""
    kept = [v for v in values if v >= 0.0]
    return statistics.median(kept) if kept else None


def _outcome(active: float, ended: bool, in_reload: bool) -> str:
    if not in_reload:
        return "not_in_reload"
    if active < 0.0:
        return "refused"
    return "waited" if ended else "cancelled"


@dataclass
class ReloadPress:
    """The reload-press lines read so far, by kind and row key."""

    tries: dict[str, dict[tuple[str | float, ...], list[dict[str, float]]]] = field(
        default_factory=lambda: {kind: {} for kind in KINDS}
    )

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind not in KINDS:
            raise ReloadPressError(f"a reload-press kind must be one of {list(KINDS)}: {kind!r}")
        if set(fields) != FIELDS[kind]:
            raise ReloadPressError(f"a {kind} line needs the fields {sorted(FIELDS[kind])}, got {sorted(fields)}")
        weapon = _name(fields, "weapon")
        values: dict[str, float]
        key: tuple[str | float, ...]
        if kind in ("reload_fire", "reload_throw"):
            planned = _number(fields, "planned", MAX_SECONDS)
            values = {
                "delay": _number(fields, "delay", MAX_SECONDS, unset=True),
                "in_reload": float(_flag(fields, "in_reload")),
                "ended": float(_flag(fields, "ended")),
                "clip_after": float(_clip(fields)),
            }
            if kind == "reload_fire":
                key = (weapon, planned)
                values["shot"] = _number(fields, "shot", MAX_SECONDS, unset=True)
                values["reload"] = _number(fields, "reload", MAX_SECONDS, unset=True)
            else:
                key = (weapon, _name(fields, "grenade"), planned)
                values["active"] = _number(fields, "active", MAX_SECONDS, unset=True)
                values["thrown"] = _number(fields, "thrown", MAX_SECONDS, unset=True)
                if values["active"] < 0.0 <= values["thrown"]:
                    raise ReloadPressError("a reload_throw try threw a throwable that never came to hand")
        elif kind == "sprint_throw":
            key = (weapon,)
            values = {
                "thrown": _number(fields, "thrown", MAX_SECONDS, unset=True),
                "speed_press": _number(fields, "speed_press", MAX_SPEED),
                "speed_low": _number(fields, "speed_low", MAX_SPEED),
                "speed_throw": _number(fields, "speed_throw", MAX_SPEED, unset=True),
                "speed_after": _number(fields, "speed_after", MAX_SPEED, unset=True),
            }
        else:
            key = (weapon,)
            values = {
                "start": _number(fields, "start", MAX_SECONDS, unset=True),
                "reload": _number(fields, "reload", MAX_SECONDS, unset=True),
                "speed_press": _number(fields, "speed_press", MAX_SPEED),
                "speed_low": _number(fields, "speed_low", MAX_SPEED),
                "speed_end": _number(fields, "speed_end", MAX_SPEED),
            }
        self.tries[kind].setdefault(key, []).append(values)

    def kinds(self) -> list[str]:
        """The kinds that have at least one line, in ``KINDS`` order."""
        return [kind for kind in KINDS if self.tries[kind]]

    def rows(self, kind: str) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for key, tries in sorted(self.tries[kind].items()):
            column = {name: [t[name] for t in tries] for name in tries[0]}
            row: dict[str, object] = {"weapon": key[0], "tries": len(tries)}
            if kind == "reload_fire":
                row |= {
                    "planned": key[1],
                    "delay": _median(column["delay"]),
                    "in_reload": int(sum(column["in_reload"])),
                    "shot": _median(column["shot"]),
                    "no_shot": sum(1 for v in column["shot"] if v < 0.0),
                    "ended": int(sum(column["ended"])),
                    "reload": _median(column["reload"]),
                    "clip_after": _median(column["clip_after"]),
                }
            elif kind == "reload_throw":
                outcomes = [_outcome(t["active"], t["ended"] == 1.0, t["in_reload"] == 1.0) for t in tries]
                row |= {
                    "grenade": key[1],
                    "planned": key[2],
                    "delay": _median(column["delay"]),
                    "in_reload": int(sum(column["in_reload"])),
                    "active": _median(column["active"]),
                    "thrown": _median(column["thrown"]),
                    "not_thrown": sum(1 for v in column["thrown"] if v < 0.0),
                    "clip_after": _median(column["clip_after"]),
                    "outcome": outcomes[0] if len(set(outcomes)) == 1 else "mixed",
                    **{name: outcomes.count(name) for name in OUTCOMES},
                }
            elif kind == "sprint_throw":
                row |= {
                    "thrown": _median(column["thrown"]),
                    "not_thrown": sum(1 for v in column["thrown"] if v < 0.0),
                    "speed_press": _median(column["speed_press"]),
                    "speed_low": _median(column["speed_low"]),
                    "speed_throw": _median(column["speed_throw"]),
                    "speed_after": _median(column["speed_after"]),
                }
            else:
                row |= {
                    "started": sum(1 for v in column["start"] if v >= 0.0),
                    "start": _median(column["start"]),
                    "reload": _median(column["reload"]),
                    "not_ended": sum(1 for v in column["reload"] if v < 0.0),
                    "speed_press": _median(column["speed_press"]),
                    "speed_low": _median(column["speed_low"]),
                    "speed_end": _median(column["speed_end"]),
                }
            out.append(row)
        return out
