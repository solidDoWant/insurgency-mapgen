"""Reading the free burst's log lines: how far each round turns a puppet's view, and whether the view comes back.

In the ``view-kick`` run the plugin aims a puppet at a wall until its first round, then leaves the view alone while
the puppet holds fire (``docs/dev/puppet-protocol.md``, "View kick lines"). It logs the view on every tick, from the
command of round 1 to 0.5 s after the last round:

``mapgen_puppet view_kick weapon=W try=T sample=I rounds=N tick=K view=PITCH,YAW fake=F``

``N`` is the rounds fired before the sample, and ``F`` is 1 when ``FL_FAKECLIENT`` is set. Sample 0 is the view of the
command that fired round 1. A try ends with ``mapgen_puppet view_kick_end weapon=W try=T samples=S rounds=N``. A try
that a round end cuts short has no end line and plays again from sample 0; its samples are left out and it counts in
``cut_tries``. Angles are degrees. The game's pitch is positive down, so a climb is a fall of the pitch.

The kick of round N turns the view in the ticks after it, so the climb of a round is the climb from the first sample
after it to the first sample after the next round. Per weapon the document gives means over all rounds of all tries:

- ``climb_per_round`` and ``side_per_round`` (positive left) of every round but the last, whose kick the next round
  replaces, and ``ticks_between_rounds``, the median;
- ``last_round_climb``: from the first sample after the last round to the highest view after it;
- ``total_climb``: from sample 0 to the highest view after the last round, and ``returned``: how far the view had come
  down from there at the last sample;
- ``vertical_mean``, the mean of the weapon's ``recoil_vertical_range`` in the theater the server plays, and
  ``ratio_to_vertical``, the climb per round over it;
- ``kick_mean``, the part of ``vertical_mean`` that turns the view (1 less the mean of ``recoil_aim_punch``), and
  ``ratio_to_kick``, the climb per round over it. This is the ratio that the engine's kick rule gives a number for.

Without the theater, or without a key in it, the last four are null. ``fake_client`` says whether any sample had the
flag. ``states`` lists the stances and fitted upgrades of the tries (``mapgen.build.measured_state``). It is empty for a
log without state lines, and such a log shows no "no effect" of an upgrade or a stance. ``missing`` names the weapons of
the run without a finished try.

The log is untrusted input: a malformed line, a sample out of order or an end line that does not fit its samples stops
the read with ``ViewKickError`` naming the line. The output is sorted and rounded, so the same log gives the same bytes.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from mapgen.analyze.output import dumps
from mapgen.build.aim import _wrap
from mapgen.build.measured_state import MeasuredState, MeasuredStateError, read_states
from mapgen.build.theater import Record, Sourced

SCHEMA_VERSION = 1
DECIMALS = 4
VERTICAL_KEY = "recoil/recoil_vertical_range"
PUNCH_KEY = "recoil/recoil_aim_punch"

MAX_LINE = 1024
_NUMBER = r"-?\d{1,6}(?:\.\d{1,6})?"
_SAMPLE = re.compile(
    r"mapgen_puppet view_kick weapon=(?P<weapon>\w{1,64}) try=(?P<number>\d{1,6}) sample=(?P<sample>\d{1,6})"
    rf" rounds=(?P<rounds>\d{{1,3}}) tick=(?P<tick>\d{{1,10}}) view=(?P<pitch>{_NUMBER}),(?P<yaw>{_NUMBER})"
    r" fake=(?P<fake>[01])\s*$",
    re.ASCII,
)
_END = re.compile(
    r"mapgen_puppet view_kick_end weapon=(?P<weapon>\w{1,64}) try=(?P<number>\d{1,6})"
    r" samples=(?P<samples>\d{1,6}) rounds=(?P<rounds>\d{1,3})\s*$",
    re.ASCII,
)
_ANY = re.compile(r"mapgen_puppet view_kick(?:_end)? ")


class ViewKickError(ValueError):
    """A log whose view kick lines cannot be read."""


class _Sample(NamedTuple):
    rounds: int
    tick: int
    pitch: float
    yaw: float
    fake: bool


@dataclass
class _Try:
    weapon: str
    number: int
    samples: list[_Sample]


@dataclass
class _Weapon:
    tries: list[_Try] = field(default_factory=list)
    cut: int = 0


def _add_sample(match: re.Match[str], running: _Try | None) -> _Try:
    """The running try with the sample of `match`: a new one at sample 0."""
    weapon, number, index = match["weapon"], int(match["number"]), int(match["sample"])
    sample = _Sample(
        int(match["rounds"]), int(match["tick"]), float(match["pitch"]), float(match["yaw"]), match["fake"] == "1"
    )
    if index == 0:
        if sample.rounds != 0:
            raise ViewKickError("sample 0 comes after a round")
        return _Try(weapon, number, [sample])
    if running is None or (running.weapon, running.number, len(running.samples)) != (weapon, number, index):
        raise ViewKickError(f"sample {index} of try {number} of {weapon} does not follow the sample before it")
    last = running.samples[-1]
    if sample.tick <= last.tick or not last.rounds <= sample.rounds <= last.rounds + 1:
        raise ViewKickError("the tick does not rise, or the rounds do not rise by at most one")
    running.samples.append(sample)
    return running


def _tries(lines: Iterable[str]) -> dict[str, _Weapon]:
    """The finished tries and the count of cut tries, by weapon."""
    weapons: dict[str, _Weapon] = {}
    running: _Try | None = None
    for line_number, line in enumerate(lines, start=1):
        if _ANY.search(line) is None:
            continue
        text = line[:MAX_LINE]
        try:
            if (match := _SAMPLE.search(text)) is not None:
                before = running
                running = _add_sample(match, before)
                if before is not None and running is not before:
                    weapons.setdefault(before.weapon, _Weapon()).cut += 1
            elif (match := _END.search(text)) is not None:
                got = None if running is None else (running.weapon, running.number, len(running.samples))
                if running is None or got != (match["weapon"], int(match["number"]), int(match["samples"])):
                    raise ViewKickError("the end line does not fit the samples before it")
                if running.samples[-1].rounds != int(match["rounds"]) or int(match["rounds"]) < 2:
                    raise ViewKickError("the end line has other rounds than its samples, or fewer than 2")
                weapons.setdefault(running.weapon, _Weapon()).tries.append(running)
                running = None
            else:
                raise ViewKickError("malformed view kick line")
        except ViewKickError as exc:
            raise ViewKickError(f"line {line_number}: {exc}") from exc
    if running is not None:
        weapons.setdefault(running.weapon, _Weapon()).cut += 1
    return weapons


def _mean_of_range(values: Mapping[str, Sourced], key: str) -> float | None:
    """The mean of a theater range: a number, or two numbers; None without the key."""
    entry = values.get(key)
    if entry is None or isinstance(entry.value, str):
        return None
    numbers = entry.value if isinstance(entry.value, list) else [entry.value]
    return (numbers[0] + numbers[-1]) / 2.0 if numbers else None


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, DECIMALS) + 0.0


def _ratio(value: float, of: float | None) -> float | None:
    return None if of is None or math.isclose(of, 0.0, abs_tol=1e-9) else value / of


def _entry(
    weapon: str, found: _Weapon, record: Record | None, states: Mapping[tuple[str, int], MeasuredState]
) -> dict[str, object]:
    climbs: list[float] = []
    sides: list[float] = []
    gaps: list[int] = []
    last_climbs: list[float] = []
    totals: list[float] = []
    returned: list[float] = []
    for one in found.tries:
        # The first sample after each round.
        after: dict[int, _Sample] = {}
        for sample in one.samples:
            after.setdefault(sample.rounds, sample)
        rounds = one.samples[-1].rounds
        for number in range(1, rounds):
            here, there = after[number], after[number + 1]
            climbs.append(here.pitch - there.pitch)
            sides.append(_wrap(there.yaw - here.yaw))
            gaps.append(there.tick - here.tick)
        top = min(sample.pitch for sample in one.samples if sample.rounds == rounds)
        last_climbs.append(after[rounds].pitch - top)
        totals.append(one.samples[0].pitch - top)
        returned.append(one.samples[-1].pitch - top)
    values: Mapping[str, Sourced] = {} if record is None else record.values
    vertical, punch = _mean_of_range(values, VERTICAL_KEY), _mean_of_range(values, PUNCH_KEY)
    kick = None if vertical is None or punch is None else vertical * (1.0 - punch)
    climb = statistics.fmean(climbs)
    seen = {states[weapon, one.number] for one in found.tries if (weapon, one.number) in states}
    return {
        "weapon": weapon,
        "tries": len(found.tries),
        "cut_tries": found.cut,
        "rounds": len(climbs) + len(found.tries),
        "ticks_between_rounds": statistics.median_low(gaps),
        "climb_per_round": _rounded(climb),
        "side_per_round": _rounded(statistics.fmean(sides)),
        "last_round_climb": _rounded(statistics.fmean(last_climbs)),
        "total_climb": _rounded(statistics.fmean(totals)),
        "returned": _rounded(statistics.fmean(returned)),
        "vertical_mean": _rounded(vertical),
        "ratio_to_vertical": _rounded(_ratio(climb, vertical)),
        "kick_mean": _rounded(kick),
        "ratio_to_kick": _rounded(_ratio(climb, kick)),
        "states": [state.document() for state in sorted(seen)],
        "fake_client": any(sample.fake for one in found.tries for sample in one.samples),
    }


def read_view_kick(
    lines: Iterable[str], planned: Sequence[str], records: Iterable[Record] | None = None
) -> dict[str, object]:
    """The view kick document of a run of the weapons `planned`; `records` are the weapon records of the theater the
    server plays, or None when it has none."""
    lines = list(lines)
    found = _tries(lines)
    try:
        states = read_states(lines)
    except MeasuredStateError as exc:
        raise ViewKickError(str(exc)) from exc
    by_name = {record.name: record for record in records or ()}
    return {
        "schema_version": SCHEMA_VERSION,
        "weapons": [
            _entry(weapon, tries, by_name.get(weapon.lower()), states)
            for weapon, tries in sorted(found.items())
            if tries.tries
        ],
        "missing": sorted(name for name in set(planned) if name not in found or not found[name].tries),
    }


def to_json(document: dict[str, object]) -> str:
    return dumps(document).decode("utf-8")
