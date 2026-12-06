"""The ``mapgen_puppet measure damage`` lines of an engine measurement run: health lost per bullet.

One line is one bullet fired at a stationary bot target (``docs/dev/puppet-protocol.md``, "Measurement
lines"). The puppet plans a hit group and logs the hit group that the bullet traced. A line whose traced
group differs from the planned one did not measure the planned group: it is counted as a ``mismatch`` of
its row and its loss is left out. ``rows`` gives one row for each weapon, ammo type, armour item, planned
hit group and distance, with the tries, the mismatches and the median health lost over the tries that
traced the planned group (null when none did). The rows are sorted, so the same lines give the same bytes.

The reader works on already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls
it for the ``damage`` kind.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

# The hit groups of a player, as the theater's ``damagehitgroups`` block names them.
HIT_GROUPS = ("chest", "head", "leftarm", "leftleg", "rightarm", "rightleg", "stomach")
# The armour of a target that wears none.
NO_ARMOUR = "none"
MAX_DISTANCE = 32768.0
MAX_LOST = 10000.0
FIELDS = frozenset({"map", "uid", "weapon", "ammo", "armour", "hitgroup", "traced", "distance", "lost"})


class DamageError(ValueError):
    """A damage line that is not valid."""


def _group(fields: Mapping[str, str], key: str) -> str:
    if fields[key] not in HIT_GROUPS:
        raise DamageError(f"{key} must be one of {list(HIT_GROUPS)}: {fields[key]!r}")
    return fields[key]


def _bounded(fields: Mapping[str, str], key: str, upper: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise DamageError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= upper:
        raise DamageError(f"{key} is out of range: {fields[key]!r}")
    return value


@dataclass
class Damage:
    """The damage lines read so far, by weapon, ammo, armour, planned hit group and distance."""

    lost: dict[tuple[str, str, str, str, float], list[float]] = field(default_factory=dict)
    mismatches: dict[tuple[str, str, str, str, float], int] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        planned, traced = _group(fields, "hitgroup"), _group(fields, "traced")
        key = (
            fields["weapon"],
            fields["ammo"],
            fields["armour"],
            planned,
            _bounded(fields, "distance", MAX_DISTANCE),
        )
        lost = _bounded(fields, "lost", MAX_LOST)
        self.lost.setdefault(key, [])
        self.mismatches.setdefault(key, 0)
        if traced == planned:
            self.lost[key].append(lost)
        else:
            self.mismatches[key] += 1

    def rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "ammo": ammo,
                "armour": armour,
                "hitgroup": group,
                "distance": distance,
                "tries": len(values),
                "mismatches": self.mismatches[key],
                "lost": statistics.median(values) if values else None,
            }
            for key, values in sorted(self.lost.items())
            for weapon, ammo, armour, group, distance in [key]
        ]
