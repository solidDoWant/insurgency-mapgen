"""The stock-fire lines of a measurement run: how a stock bot aims and fires after it sees a player.

Each try of the plugin's ``stock_fire`` step (``docs/dev/puppet-protocol.md``, "Measurement lines") puts one stock
Insurgent bot ``range`` units from a still puppet, in a dark or a bright room (``LIGHTS``), and watches it for
``watch`` game seconds from the moment the bot first has the puppet in view. The lines of a try:

- ``stock_fire_shot``: one shot. ``t`` is the game seconds since the first sight. ``angle`` is the degrees between
  the bullet's direction and the puppet's chest, before the weapon's own spread. ``source`` says where the direction
  comes from: ``bullet`` (what the game sent for the bullet), ``muzzle`` (the muzzle at the shot, without the aim
  punch) or ``none`` (no direction: ``angle`` is -1).
- ``stock_fire_hit``: one bullet that damaged the puppet, at ``t``.
- ``stock_fire``: the end of the try. ``sight`` is the seconds from the bot's move to its first sight, -1 when it did
  not see the puppet. ``shots`` and ``hits`` count the lines of the try.

Before the first try, one ``stock_fire_setting`` line for each bot setting of the run (``mapgen.build.bot_settings``)
gives the value ``asked`` for and the ``value`` the game then holds, ``missing`` for a cvar it does not have.

``try`` numbers the tries of the run and never repeats in it, so lines of a try that a round end cut short stay
apart. A try without its last line is left out.

``rows`` gives one row for each light and range over its tries:

- ``tries``, ``seen`` (tries in which the bot saw the puppet), ``fired`` (tries with a shot), ``weapons`` (the
  weapons the bot held) and the medians of ``distance`` and ``sight``;
- ``first_shot``: the median seconds from first sight to the first shot, over the tries with a shot;
- ``seconds``: for each full second since sight, the shots, the median ``angle`` of those that have one, the hits,
  and ``hits_per_try`` (the hits over the seen tries, which is the hits per second);
- ``shots``, ``hits``, ``hits_per_second`` (the hits over the watched seconds of the seen tries) and
  ``muzzle_angles`` (the shots whose angle has the source ``muzzle``);
- ``bursts``, ``burst_shots`` and ``burst_pause``: a burst is a run of shots with less than ``BURST_GAP`` seconds
  between two of them. A pause runs from the last shot of a burst to the first of the next. A burst that can go
  on past the end of the watch does not count for the median number of shots;
- ``lost_lines``: the shot and hit lines that the last lines of the tries count but the log does not hold.

``settings_rows`` gives one row for each bot setting: ``name``, ``asked``, ``value`` (null when missing) and ``kept``,
whether the game holds the number asked for. A run that sets them again must read the same value again.

A value without data is null. The rows are sorted, so the same lines give the same bytes. The reader works on
already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from mapgen.stats import median

STEP = "stock_fire"
SHOT = "stock_fire_shot"
HIT = "stock_fire_hit"
SETTING = "stock_fire_setting"
KINDS = (STEP, SHOT, HIT, SETTING)
SETTINGS_SECTION = "stock_fire_settings"
_MISSING = "missing"
LIGHTS = ("bright", "dark")
SOURCES = ("bullet", "muzzle", "none")
_COMMON = frozenset({"map", "uid", "light", "range", "try"})
FIELDS: dict[str, frozenset[str]] = {
    STEP: _COMMON | {"weapon", "distance", "watch", "sight", "shots", "hits"},
    SHOT: _COMMON | {"shot", "t", "angle", "source"},
    HIT: _COMMON | {"hit", "t", "damage"},
    SETTING: frozenset({"map", "uid", "name", "asked", "value"}),
}
# Above the longest cycle of an automatic weapon (about 0.13 s) and below the shortest wait between two bursts,
# the 0.4 s of the servers' bot_attack_retarget_mintime.
BURST_GAP = 0.3
MAX_RANGE = 32768
MAX_COUNT = 100000
MAX_WATCH = 60.0
MAX_WAIT = 600.0
MAX_DAMAGE = 100000.0
MAX_SETTING = 100000.0

_Key = tuple[str, int, int]


class StockFireError(ValueError):
    """A stock-fire line that is not valid."""


def _count(fields: Mapping[str, str], name: str, low: int = 0, high: int = MAX_COUNT) -> int:
    text = fields[name]
    if not text.isascii() or not text.isdigit() or len(text) > 6 or not low <= int(text) <= high:
        raise StockFireError(f"{name} must be a whole number from {low} to {high}: {text!r}")
    return int(text)


def _number(fields: Mapping[str, str], name: str, high: float) -> float:
    try:
        value = float(fields[name])
    except ValueError as exc:
        raise StockFireError(f"{name} is not a number: {fields[name]!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= high:
        raise StockFireError(f"{name} must be from 0 to {high}: {fields[name]!r}")
    return value


def _optional(fields: Mapping[str, str], name: str, high: float) -> float | None:
    """The number of a field in which -1 means that there is none."""
    try:
        absent = float(fields[name]) == -1.0
    except ValueError:
        absent = False
    return None if absent else _number(fields, name, high)


@dataclass(frozen=True)
class _Shot:
    t: float
    angle: float | None
    source: str


@dataclass(frozen=True)
class _Try:
    weapon: str
    distance: float
    watch: float
    sight: float | None
    shots: int
    hits: int


def _bursts(times: Sequence[float]) -> list[list[float]]:
    bursts: list[list[float]] = []
    for t in sorted(times):
        if bursts and t - bursts[-1][-1] < BURST_GAP:
            bursts[-1].append(t)
        else:
            bursts.append([t])
    return bursts


@dataclass
class StockFire:
    """The stock-fire lines read so far, by light, range and try number, and the bot settings by name."""

    tries: dict[_Key, _Try] = field(default_factory=dict)
    shots: dict[_Key, list[_Shot]] = field(default_factory=dict)
    hits: dict[_Key, list[float]] = field(default_factory=dict)
    settings: dict[str, tuple[float, float | None]] = field(default_factory=dict)

    def _add_setting(self, fields: Mapping[str, str]) -> None:
        held = None if fields["value"] == _MISSING else _number(fields, "value", MAX_SETTING)
        read = _number(fields, "asked", MAX_SETTING), held
        name = fields["name"]
        if self.settings.setdefault(name, read) != read:
            raise StockFireError(f"the bot setting {name} has two values: {self.settings[name]} and {read}")

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind == SETTING:
            self._add_setting(fields)
            return
        if fields["light"] not in LIGHTS:
            raise StockFireError(f"light must be one of {list(LIGHTS)}: {fields['light']!r}")
        key = (fields["light"], _count(fields, "range", 1, MAX_RANGE), _count(fields, "try", 1))
        if kind == SHOT:
            _count(fields, "shot", 1)
            source = fields["source"]
            if source not in SOURCES:
                raise StockFireError(f"source must be one of {list(SOURCES)}: {source!r}")
            angle = _optional(fields, "angle", 180.0)
            if (angle is None) != (source == "none"):
                raise StockFireError(f"a shot has an angle of -1 only with the source none: {fields['angle']!r}")
            self.shots.setdefault(key, []).append(_Shot(_number(fields, "t", MAX_WATCH), angle, source))
        elif kind == HIT:
            _count(fields, "hit", 1)
            _number(fields, "damage", MAX_DAMAGE)
            self.hits.setdefault(key, []).append(_number(fields, "t", MAX_WATCH))
        else:
            if key in self.tries:
                raise StockFireError(f"the try {key[2]} at {key[1]} units ({key[0]}) ends twice")
            watch = _number(fields, "watch", MAX_WATCH)
            if watch <= 0.0:
                raise StockFireError(f"watch must be above 0: {fields['watch']!r}")
            distance, sight = _number(fields, "distance", MAX_RANGE), _optional(fields, "sight", MAX_WAIT)
            counts = _count(fields, "shots"), _count(fields, "hits")
            self.tries[key] = _Try(fields["weapon"], distance, watch, sight, *counts)

    def rows(self) -> list[dict[str, object]]:
        cells: dict[tuple[str, int], list[_Key]] = {}
        for key in sorted(self.tries):
            cells.setdefault(key[:2], []).append(key)
        return [self._row(light, distance, keys) for (light, distance), keys in sorted(cells.items())]

    def _row(self, light: str, distance: int, keys: Sequence[_Key]) -> dict[str, object]:
        tries = [self.tries[key] for key in keys]
        shots = [self.shots.get(key, []) for key in keys]
        hits = [self.hits.get(key, []) for key in keys]
        seen = sum(one.sight is not None for one in tries)
        watched = sum(one.watch for one in tries if one.sight is not None)
        every_shot = [shot for one in shots for shot in one]
        every_hit = [t for one in hits for t in one]
        sizes: list[int] = []
        pauses: list[float] = []
        count = 0
        for one, fired in zip(tries, shots, strict=True):
            bursts = _bursts([shot.t for shot in fired])
            count += len(bursts)
            pauses += [round(after[0] - before[-1], 3) for before, after in pairwise(bursts)]
            sizes += [len(burst) for burst in bursts if burst[-1] + BURST_GAP <= one.watch]
        return {
            "light": light,
            "range": distance,
            "tries": len(tries),
            "seen": seen,
            "fired": sum(bool(fired) for fired in shots),
            "weapons": sorted({one.weapon for one in tries}),
            "distance": median(one.distance for one in tries),
            "sight": median(one.sight for one in tries if one.sight is not None),
            "first_shot": median(min(shot.t for shot in fired) for fired in shots if fired),
            "seconds": [
                self._second(second, every_shot, every_hit, seen)
                for second in range(math.ceil(max(one.watch for one in tries)))
            ],
            "shots": len(every_shot),
            "hits": len(every_hit),
            "hits_per_second": round(len(every_hit) / watched, 4) if watched else None,
            "muzzle_angles": sum(shot.source == "muzzle" for shot in every_shot),
            "bursts": count,
            "burst_shots": median(sizes),
            "burst_pause": median(pauses),
            "lost_lines": sum(one.shots + one.hits for one in tries) - len(every_shot) - len(every_hit),
        }

    @staticmethod
    def _second(second: int, shots: Sequence[_Shot], hits: Sequence[float], seen: int) -> dict[str, object]:
        fired = [shot for shot in shots if second <= shot.t < second + 1]
        landed = sum(second <= t < second + 1 for t in hits)
        return {
            "second": second,
            "shots": len(fired),
            "angle": median(shot.angle for shot in fired if shot.angle is not None),
            "hits": landed,
            "hits_per_try": round(landed / seen, 4) if seen else None,
        }

    def sections(self) -> dict[str, object]:
        """The rows, when at least one try ended, and the bot settings, when the run logged them."""
        tries: dict[str, object] = {STEP: self.rows()} if self.tries else {}
        return tries | ({SETTINGS_SECTION: self.settings_rows()} if self.settings else {})

    def settings_rows(self) -> list[dict[str, object]]:
        return [
            {"name": name, "asked": asked, "value": value, "kept": value == asked}
            for name, (asked, value) in sorted(self.settings.items())
        ]
