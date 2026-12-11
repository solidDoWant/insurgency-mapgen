"""The ``mapgen_puppet measure lean`` lines of an engine measurement run: whether a puppet can lean.

The stock bot controller never leans, so the plugin checks whether a lean pressed in a puppet's user
command moves the player (``docs/dev/puppet-protocol.md``, "Measurement lines"). One line is one try in
one stance (``STANCES``) and one lean (``LEANS``): the puppet faces +x (so +y is to its left), reads where
it is, holds the lean button until the lean is full and reads again. The line gives the changes of the
eye (which the game does not lean), of the shot origin (the eye plus the lean; ``shot`` 0 when the plugin
could not read it), of the hull centre and of the middle of the head hitbox (``head_hit`` 0 when a reading
found no head) and the lean send props at the reading. The ``none`` lean holds no button: its changes are
the noise of standing still.

A ``mapgen_puppet lean_ticks`` line before a lean line gives ``ticks``: the game ticks from the press of the
lean button until ``m_flLean`` last changed, which is how long a full lean takes (-1 when the plugin could
not time it). It is a line of its own because an older reader rejects a lean line with a field it does not
know, and skips this line. ``mapgen.build.measure`` passes its ``ticks`` to the next lean line of the same
puppet, stance and lean; a lean line without one counts as not timed.

``rows`` gives one row for each stance and lean, with the tries, ``moved`` (``yes`` when the eye, the shot
origin or the head moved more than ``MOVED_UNITS`` along the floor in every try, ``no`` when in none,
``mixed`` otherwise), the median of each change (the shot and head medians only over the tries that read
them, null without one), the distinct lean send prop values, the median ``m_flLean`` and the median
``ticks`` over the tries that timed the lean (null without one). The rows are sorted, so the same lines give
the same bytes.

The reader works on already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls
it for the ``lean`` kind.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

# Player stances as the game numbers them (m_iCurrentStance): standing, crouched, prone.
STANCES = (0, 1, 2)
LEANS = ("left", "none", "right")
# An eye that moved this far or less along the floor did not move: the noise of a player standing still.
MOVED_UNITS = 1.0
# The largest change a line may give, in units; a lean moves the eye by far less.
MAX_SHIFT = 256.0
# The bounds of the lean send props and of the hit group; -1 means the player has no such prop.
MAX_PROP = 16
MAX_AMOUNT = 1000.0
# The most ticks a timing may give: the plugin holds a lean for at most 3 seconds, far fewer ticks.
MAX_TICKS = 100_000
# The value of ``ticks`` when the plugin did not time the lean.
NO_TICKS = "-1"
# The fields of a lean_ticks line.
TICKS_FIELDS = frozenset({"map", "uid", "stance", "lean", "ticks"})
_SHIFTS = ("eye_dx", "eye_dy", "eye_dz", "shot_dx", "shot_dy", "shot_dz", "hull_dx", "hull_dy", "head_dy")
FIELDS = frozenset(
    {"map", "uid", "stance", "lean", "shot", "head_hit", "group", "lean_type", "desired", "amount", *_SHIFTS}
)


class LeanError(ValueError):
    """A lean line that is not valid."""


def _float(fields: Mapping[str, str], key: str, bound: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise LeanError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or abs(value) > bound:
        raise LeanError(f"{key} is out of range: {fields[key]!r}")
    return value


def _int(fields: Mapping[str, str], key: str, low: int, high: int) -> int:
    text = fields[key]
    if not text.lstrip("-").isdigit() or not low <= int(text) <= high:
        raise LeanError(f"{key} must be a whole number from {low} to {high}: {text!r}")
    return int(text)


@dataclass(frozen=True)
class _LeanTry:
    shifts: dict[str, float]
    shot: bool
    head: bool
    lean_type: int
    desired: int
    amount: float
    ticks: int

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _LeanTry:
        _int(fields, "group", -1, MAX_PROP)
        return cls(
            shifts={key: _float(fields, key, MAX_SHIFT) for key in _SHIFTS},
            shot=_int(fields, "shot", 0, 1) == 1,
            head=_int(fields, "head_hit", 0, 1) == 1,
            lean_type=_int(fields, "lean_type", -1, MAX_PROP),
            desired=_int(fields, "desired", -1, MAX_PROP),
            amount=_float(fields, "amount", MAX_AMOUNT),
            ticks=_int({"ticks": fields.get("ticks", NO_TICKS)}, "ticks", -1, MAX_TICKS),
        )

    def moved(self) -> bool:
        shifts = [math.hypot(self.shifts["eye_dx"], self.shifts["eye_dy"])]
        if self.shot:
            shifts.append(math.hypot(self.shifts["shot_dx"], self.shifts["shot_dy"]))
        if self.head:
            shifts.append(abs(self.shifts["head_dy"]))
        return max(shifts) > MOVED_UNITS


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _yes_no(flags: list[bool]) -> str:
    return "yes" if all(flags) else "no" if not any(flags) else "mixed"


@dataclass
class Lean:
    """The lean lines read so far, by stance and lean."""

    tries: dict[tuple[int, str], list[_LeanTry]] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        """Adds a lean line; ``fields`` may carry the ``ticks`` of the lean_ticks line before it."""
        stance = _int(fields, "stance", min(STANCES), max(STANCES))
        lean = fields["lean"]
        if lean not in LEANS:
            raise LeanError(f"lean must be one of {list(LEANS)}: {lean!r}")
        self.tries.setdefault((stance, lean), []).append(_LeanTry.read(fields))

    def rows(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for (stance, lean), tries in sorted(self.tries.items()):
            row: dict[str, object] = {"stance": stance, "lean": lean, "tries": len(tries)}
            row["moved"] = _yes_no([t.moved() for t in tries])
            for key in _SHIFTS:
                counted = [t for t in tries if t.shot] if key.startswith("shot") else tries
                if key == "head_dy":
                    counted = [t for t in tries if t.head]
                row[key] = _median([t.shifts[key] for t in counted])
            row["lean_type"] = sorted({t.lean_type for t in tries})
            row["desired"] = sorted({t.desired for t in tries})
            row["amount"] = statistics.median(t.amount for t in tries)
            ticks = _median([float(t.ticks) for t in tries if t.ticks >= 0])
            row["ticks"] = None if ticks is None else ticks if ticks % 1 else int(ticks)
            out.append(row)
        return out
