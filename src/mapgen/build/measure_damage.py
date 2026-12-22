"""The ``mapgen_puppet measure damage`` lines of an engine measurement run: health lost per bullet.

One line is one bullet fired at a stationary bot target (``docs/dev/puppet-protocol.md``, "Measurement
lines"). The puppet plans a hit group and logs the hit group that the bullet traced. A line whose traced
group differs from the planned one did not measure the planned group: it is counted as a ``mismatch`` of
its row and its loss is left out. ``rows`` gives one row for each weapon, ammo type, armour item, planned
hit group and distance, with the tries, the mismatches and the median health lost over the tries that
traced the planned group (null when none did). The rows are sorted, so the same lines give the same bytes.

The puppet also writes one ``damage_shot`` line for every bullet that left the gun, a hit or a miss, with
the number of pellets whose trace met the target (a shotgun fires several a shot). ``ShotCounts`` gives one
row for each weapon, ammo type, armour item, planned hit group and distance: the ``shots``, ``hits`` and
``misses``, the ``pellets`` of each shot (sorted) and the median health ``lost`` over all shots. Spread
lowers the pellets little by little with distance; a range limit cuts them or the damage to nothing.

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
SHOT_KIND = "damage_shot"
SHOT_FIELDS = frozenset(
    {"map", "uid", "weapon", "ammo", "armour", "hitgroup", "distance", "shot", "result", "pellets", "lost"}
)
SHOT_RESULTS = ("hit", "miss")
MAX_PELLETS = 1000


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


def _count(fields: Mapping[str, str], key: str, upper: float) -> int:
    value = _bounded(fields, key, upper)
    if not value.is_integer():
        raise DamageError(f"{key} is not a whole number: {fields[key]!r}")
    return int(value)


@dataclass
class ShotCounts:
    """The ``damage_shot`` lines read so far: the ``(result, pellets, lost)`` of each shot."""

    shots: dict[tuple[str, str, str, str, float], list[tuple[str, int, float]]] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        key = (
            fields["weapon"],
            fields["ammo"],
            fields["armour"],
            _group(fields, "hitgroup"),
            _bounded(fields, "distance", MAX_DISTANCE),
        )
        if fields["result"] not in SHOT_RESULTS:
            raise DamageError(f"result must be one of {list(SHOT_RESULTS)}: {fields['result']!r}")
        _count(fields, "shot", MAX_LOST)
        pellets = _count(fields, "pellets", MAX_PELLETS)
        lost = _bounded(fields, "lost", MAX_LOST)
        self.shots.setdefault(key, []).append((fields["result"], pellets, lost))

    def rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "ammo": ammo,
                "armour": armour,
                "hitgroup": group,
                "distance": distance,
                "shots": len(shots),
                "hits": sum(result == "hit" for result, _, _ in shots),
                "misses": sum(result == "miss" for result, _, _ in shots),
                "pellets": sorted(pellets for _, pellets, _ in shots),
                "lost": statistics.median(lost for _, _, lost in shots),
            }
            for key, shots in sorted(self.shots.items())
            for weapon, ammo, armour, group, distance in [key]
        ]

    def sections(self) -> dict[str, object]:
        """The ``damage_shots`` section, only when the run logged its lines."""
        return {"damage_shots": self.rows()} if self.shots else {}


@dataclass
class Damage:
    """The damage lines read so far, by weapon, ammo, armour, planned hit group and distance."""

    lost: dict[tuple[str, str, str, str, float], list[float]] = field(default_factory=dict)
    mismatches: dict[tuple[str, str, str, str, float], int] = field(default_factory=dict)
    # The damage_shot lines of the same run.
    shots: ShotCounts = field(default_factory=ShotCounts)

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
