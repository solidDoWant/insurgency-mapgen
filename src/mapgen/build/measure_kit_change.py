"""The ``kit_change_at`` lines of an engine measurement run: when a kit change made in a resupply zone takes effect.

A ``kit_change_at`` line is one try in which the puppet resupplied with the primary ``old`` in its kit,
waited ``wait`` seconds, then changed the kit to the primary ``new`` (sold the kit and bought ``new``) and
sent a resupply on every command until it held ``new``, or, past the resupply delay, forced a respawn.
``delay`` is the resupply delay in seconds that the try ran with. ``resupply_tick``, ``change_tick`` and
``took_tick`` are the game ticks of the first resupply, of the change and of the first command at which the
puppet held ``new``. ``seconds`` is the game seconds from the change to that command, ``after_resupply`` from
the first resupply to it. ``by`` names what gave the new weapon (``BY``): ``buy`` (held right after the buy),
``resupply`` or ``respawn``.

``rows`` gives one row for each delay, wait and pair of weapons, with the tries, the count of each ``by``
value, and the median, smallest and largest ``seconds`` and ``after_resupply``. The rows are sorted, so the
same lines give the same bytes. The reader works on already parsed ``key=value`` fields;
``mapgen.build.measure`` parses the lines and calls it for the ``kit_change_at`` kind.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

KIND = "kit_change_at"
BY = ("buy", "resupply", "respawn")
# A try runs at most a few minutes of game time; a wait or a delay past this is not a measurement.
MAX_SECONDS = 600.0
MAX_TICK = 2**31 - 1
# The plugin logs the wait to 2 decimals and the seconds to 4; a sum may read that much off.
ROUNDING = 0.01
FIELDS = frozenset(
    {
        "map",
        "uid",
        "wait",
        "delay",
        "old",
        "new",
        "resupply_tick",
        "change_tick",
        "took_tick",
        "seconds",
        "after_resupply",
        "by",
    }
)


class KitChangeError(ValueError):
    """A kit_change_at line that is not valid."""


def _number(fields: Mapping[str, str], key: str) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise KitChangeError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= MAX_SECONDS:
        raise KitChangeError(f"{key} must be from 0 to {MAX_SECONDS}: {fields[key]!r}")
    return value


def _tick(fields: Mapping[str, str], key: str) -> int:
    text = fields[key]
    if not text.isdigit() or int(text) > MAX_TICK:
        raise KitChangeError(f"{key} must be a tick from 0 to {MAX_TICK}: {text!r}")
    return int(text)


@dataclass(frozen=True)
class _Try:
    by: str
    seconds: float
    after_resupply: float


@dataclass
class KitChange:
    """The kit_change_at lines read so far, by delay, wait and pair of weapons."""

    tries: dict[tuple[int, float, str, str], list[_Try]] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        old, new = fields["old"], fields["new"]
        if not old or not new:
            raise KitChangeError("old and new must name weapons")
        if old == new:
            raise KitChangeError(f"a kit change needs two weapons, got {old!r} twice")
        wait = _number(fields, "wait")
        delay_text = fields["delay"]
        if not delay_text.isdigit() or int(delay_text) > MAX_SECONDS:
            raise KitChangeError(f"delay must be whole seconds from 0 to {MAX_SECONDS}: {delay_text!r}")
        resupplied, changed, took = (_tick(fields, key) for key in ("resupply_tick", "change_tick", "took_tick"))
        if not resupplied <= changed <= took:
            raise KitChangeError(f"the ticks must not go back: {resupplied}, {changed}, {took}")
        seconds = _number(fields, "seconds")
        after_resupply = _number(fields, "after_resupply")
        if after_resupply + ROUNDING < seconds + wait:
            raise KitChangeError(f"after_resupply {after_resupply} is below the wait {wait} plus the seconds {seconds}")
        by = fields["by"]
        if by not in BY:
            raise KitChangeError(f"by must be one of {list(BY)}: {by!r}")
        if by == "buy" and took != changed:
            raise KitChangeError("a buy gives the weapon at the tick of the change")
        key = (int(delay_text), wait, old, new)
        self.tries.setdefault(key, []).append(_Try(by, seconds, after_resupply))

    def rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for (delay, wait, old, new), tries in sorted(self.tries.items()):
            seconds = [t.seconds for t in tries]
            after = [t.after_resupply for t in tries]
            row: dict[str, object] = {"delay": delay, "wait": wait, "old": old, "new": new, "tries": len(tries)}
            row.update({by: sum(t.by == by for t in tries) for by in BY})
            row.update(
                {
                    "seconds": statistics.median(seconds),
                    "seconds_min": min(seconds),
                    "seconds_max": max(seconds),
                    "after_resupply": statistics.median(after),
                    "after_resupply_min": min(after),
                    "after_resupply_max": max(after),
                }
            )
            rows.append(row)
        return rows
