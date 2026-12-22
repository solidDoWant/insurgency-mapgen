"""The bot-fire lines of a measurement run: how suppression changes the fire of a stock bot.

One stock bot, held in place in the open, fires at a puppet that cannot die while the plugin holds the bot's
suppression at one level. The plugin (``docs/dev/puppet-protocol.md``, "Measurement lines") logs three kinds:

- ``bot_setting``: one bot setting of the game, before the first try: its ``name``, the value the run ``asked`` for
  and the ``value`` the game then has (``missing`` when the game does not have the cvar).
- ``bot_shot``: one shot of the bot. ``shot`` numbers the shots of a try from 1, and ``seconds`` is the game time
  from the start of the watch.
- ``bot_fire``: the end of one try, after its shots: the bot's ``weapon`` and ``difficulty`` (0 easy, 1 normal, 2
  hard, 3 impossible), the planned ``distance`` and ``level``, the ``round``, the seconds of the ``watch``, the
  ``shots`` and the ``hits``, the ``first`` shot (-1 without one), the ticks in each stance (``stand``,
  ``crouch``, ``prone``), the ``reloads``, the ``others`` (the game's other bots that the plugin killed
  during the watch), the distance between the ``eyes`` at the start, the farthest that the
  bot ``moved`` from its point, and the range of the level that the plugin read (``level_low``, ``level_high``).

``rows`` gives one row for each weapon, difficulty, distance and level, over all of its tries: ``per_second``
(shots over the whole watch, reloads and pauses included), ``hit_share`` (null without a shot), ``first`` (the first
shot of each try, null for none, and their median), ``burst`` and ``stance`` (the share of the ticks in each stance).
A burst is a run of shots with at most ``BURST_GAP`` seconds between them. ``burst`` holds their number, and the
median and largest number of shots (``shots``, ``most``) and the median seconds from the first shot to the last
(``seconds``). A round that restarts leaves the shots of a try with no ``bot_fire`` line: the next try's first shot
drops them.

``settings`` gives one row for each ``bot_setting`` name, with ``asked`` and ``value`` as numbers (``value`` is null
for a missing cvar). A name that the run logged again keeps the later line.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mapgen.stats import median

STEP = "bot_fire"
SHOT_KIND = "bot_shot"
SETTING_KIND = "bot_setting"
SETTINGS = "bot_fire_settings"
KINDS = (SETTING_KIND, SHOT_KIND, STEP)
STANCES = ("stand", "crouch", "prone")
FIELDS: dict[str, frozenset[str]] = {
    SETTING_KIND: frozenset({"map", "uid", "name", "asked", "value"}),
    SHOT_KIND: frozenset({"map", "uid", "shot", "seconds"}),
    STEP: frozenset(
        {"map", "uid", "weapon", "difficulty", "distance", "level", "round", "watch", "shots", "hits", "first"}
        | {*STANCES, "reloads", "others", "eyes", "moved", "level_low", "level_high"}
    ),
}
# The longest pause inside a burst, in seconds: more than two cycles of an automatic rifle at 600 rounds a
# minute, so a held trigger is one burst. The bot_shot lines of the log let a reader choose another value.
BURST_GAP = 0.25
MAX_DIFFICULTY = 3
MAX_DISTANCE = 32768.0
MAX_LEVEL = 100.0
MAX_SECONDS = 600.0
MAX_COUNT = 1_000_000
# The largest value of a bot setting: the ranges in map units are the largest settings.
MAX_SETTING = 100_000.0


class BotFireError(ValueError):
    """A bot-fire line that is not valid."""


def _count(fields: Mapping[str, str], name: str, high: int = MAX_COUNT) -> int:
    text = fields[name]
    if not text.isascii() or not text.isdigit() or len(text) > 7 or int(text) > high:
        raise BotFireError(f"{name} must be a whole number from 0 to {high}: {text!r}")
    return int(text)


def _number(fields: Mapping[str, str], name: str, high: float) -> float:
    try:
        value = float(fields[name])
    except ValueError as exc:
        raise BotFireError(f"{name} is not a number: {fields[name]!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= high:
        raise BotFireError(f"{name} must be from 0 to {high}: {fields[name]!r}")
    return value


def bursts(seconds: Sequence[float]) -> list[list[float]]:
    """The shot times, in order, split where more than ``BURST_GAP`` seconds pass between two shots."""
    out: list[list[float]] = [[seconds[0]]] if seconds else []
    for before, after in itertools.pairwise(seconds):
        # The times have 3 decimals, so the gap is rounded back to them.
        if round(after - before, 3) > BURST_GAP:
            out.append([])
        out[-1].append(after)
    return out


@dataclass(frozen=True)
class _Try:
    watch: float
    shots: tuple[float, ...]
    hits: int
    first: float | None
    stances: tuple[int, ...]
    reloads: int
    others: int
    eyes: float
    moved: float
    level_low: float
    level_high: float


@dataclass
class BotFire:
    """The bot-fire lines read so far, by weapon, difficulty, distance and level."""

    tries: dict[tuple[str, int, int, int], list[_Try]] = field(default_factory=dict)
    # The value asked for and the value read back, by the name of the setting.
    set_to: dict[str, tuple[float, float | None]] = field(default_factory=dict)
    # The shots of the try that has no bot_fire line yet.
    pending: list[float] = field(default_factory=list)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        """Note one line of ``KINDS``, whose fields the caller has checked against ``FIELDS``."""
        if kind == SETTING_KIND:
            value = None if fields["value"] == "missing" else _number(fields, "value", MAX_SETTING)
            self.set_to[fields["name"]] = (_number(fields, "asked", MAX_SETTING), value)
        elif kind == SHOT_KIND:
            self._add_shot(_count(fields, "shot"), _number(fields, "seconds", MAX_SECONDS))
        else:
            self._add_try(fields)

    def _add_shot(self, shot: int, seconds: float) -> None:
        if shot == 1:
            self.pending = []
        if shot != len(self.pending) + 1 or (self.pending and seconds < self.pending[-1]):
            raise BotFireError(f"shot {shot} at {seconds} seconds does not follow shot {len(self.pending)}")
        self.pending.append(seconds)

    def _add_try(self, fields: Mapping[str, str]) -> None:
        count, hits = _count(fields, "shots"), _count(fields, "hits")
        # With no shot, what is pending belongs to a try that a new round cut off.
        shots = tuple(self.pending) if count else ()
        self.pending = []
        if len(shots) != count:
            raise BotFireError(f"the try has {count} shots and {len(shots)} bot_shot lines")
        if hits > count:
            raise BotFireError(f"the try has {hits} hits of {count} shots")
        watch = _number(fields, "watch", MAX_SECONDS)
        if watch == 0.0:
            raise BotFireError("watch must be above 0")
        if (fields["first"] == "-1.000") != (count == 0):
            raise BotFireError(f"first must be -1 only without a shot: {fields['first']!r} with {count} shots")
        key = (
            fields["weapon"],
            _count(fields, "difficulty", MAX_DIFFICULTY),
            _count(fields, "distance", int(MAX_DISTANCE)),
            _count(fields, "level", int(MAX_LEVEL)),
        )
        _count(fields, "round")
        self.tries.setdefault(key, []).append(
            _Try(
                watch=watch,
                shots=shots,
                hits=hits,
                first=_number(fields, "first", watch) if count else None,
                stances=tuple(_count(fields, stance) for stance in STANCES),
                reloads=_count(fields, "reloads"),
                others=_count(fields, "others"),
                eyes=_number(fields, "eyes", MAX_DISTANCE),
                moved=_number(fields, "moved", MAX_DISTANCE),
                level_low=_number(fields, "level_low", MAX_LEVEL),
                level_high=_number(fields, "level_high", MAX_LEVEL),
            )
        )

    def rows(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for (weapon, difficulty, distance, level), tries in sorted(self.tries.items()):
            shots = sum(len(one.shots) for one in tries)
            hits = sum(one.hits for one in tries)
            watch = sum(one.watch for one in tries)
            ticks = [sum(one.stances[n] for one in tries) for n in range(len(STANCES))]
            runs = [run for one in tries for run in bursts(one.shots)]
            seconds = median(run[-1] - run[0] for run in runs)
            out.append(
                {
                    "weapon": weapon,
                    "difficulty": difficulty,
                    "distance": distance,
                    "level": level,
                    "tries": len(tries),
                    "watch": round(watch, 3),
                    "shots": shots,
                    "per_second": round(shots / watch, 4),
                    "hits": hits,
                    "hit_share": round(hits / shots, 4) if shots else None,
                    "first": {
                        "values": [one.first for one in tries],
                        "median": median(one.first for one in tries if one.first is not None),
                    },
                    "burst": {
                        "count": len(runs),
                        "shots": median(len(run) for run in runs),
                        "most": max((len(run) for run in runs), default=None),
                        "seconds": None if seconds is None else round(seconds, 3),
                    },
                    "stance": {
                        name: round(count / sum(ticks), 4) if sum(ticks) else None
                        for name, count in zip(STANCES, ticks, strict=True)
                    },
                    "reloads": sum(one.reloads for one in tries),
                    "others": sum(one.others for one in tries),
                    "eyes": median(one.eyes for one in tries),
                    "moved": max(one.moved for one in tries),
                    "level_low": min(one.level_low for one in tries),
                    "level_high": max(one.level_high for one in tries),
                }
            )
        return out

    def settings(self) -> list[dict[str, object]]:
        return [{"name": name, "asked": asked, "value": value} for name, (asked, value) in sorted(self.set_to.items())]

    def sections(self) -> dict[str, object]:
        """The ``bot_fire`` rows, when at least one try ended, and the bot settings, when the run logged them."""
        tries: dict[str, object] = {STEP: self.rows()} if self.tries else {}
        return tries | ({SETTINGS: self.settings()} if self.set_to else {})
