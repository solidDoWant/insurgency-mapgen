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

A try at a wall station writes one ``damage_wall`` line for every bullet in place of both. ``WallShots``
gives one row for each weapon, ammo type, armour item, planned hit group, distance and ``wall`` (the
station's thickness, 0 for the open lane), with the ``thickness`` of the wall and the ``gap`` from the
shooter's eye to its face, both measured in the map along the bullet's line (medians; the gap is null in
the open). A bullet the wall stopped is a miss and counts as a loss of 0, so the median ``lost`` of a wall
that stops the round is 0; a bullet that hit another hit group than the planned one is a ``mismatch`` and
its loss is left out.

A side try writes one ``damage_side`` line for every bullet: the target lies prone with its left side to the
shooter, and the shots go at its lower left leg, a point that only a side view of the body covers. ``SideShots``
gives one row for each weapon, ammo type, armour item, planned hit group and distance, with ``turned``, the angle
between the target's body and the line to the shooter in degrees (the median).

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
WALL_KIND = "damage_wall"
WALL_FIELDS = SHOT_FIELDS | {"traced", "wall", "thickness", "gap"}
SIDE_KIND = "damage_side"
SIDE_FIELDS = SHOT_FIELDS | {"traced", "turned"}
# What a wall or side line's ``traced`` says of a bullet that hit no named hit group.
NO_GROUP = "none"
MAX_WALL = 1024.0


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


def _result(fields: Mapping[str, str]) -> str:
    if fields["result"] not in SHOT_RESULTS:
        raise DamageError(f"result must be one of {list(SHOT_RESULTS)}: {fields['result']!r}")
    return fields["result"]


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
        result = _result(fields)
        _count(fields, "shot", MAX_LOST)
        pellets = _count(fields, "pellets", MAX_PELLETS)
        lost = _bounded(fields, "lost", MAX_LOST)
        self.shots.setdefault(key, []).append((result, pellets, lost))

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


@dataclass(frozen=True)
class _WallShot:
    """One ``damage_wall`` line; ``lost`` is None for a hit on another group than the planned one."""

    hit: bool
    pellets: int
    thickness: float
    gap: float
    lost: float | None


@dataclass
class WallShots:
    """The ``damage_wall`` lines read so far, by weapon, ammo, armour, planned group, distance and wall."""

    shots: dict[tuple[str, str, str, str, float, int], list[_WallShot]] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        planned = _group(fields, "hitgroup")
        traced = NO_GROUP if fields["traced"] == NO_GROUP else _group(fields, "traced")
        wall = _count(fields, "wall", MAX_WALL)
        hit = _result(fields) == "hit"
        _count(fields, "shot", MAX_LOST)
        lost = _bounded(fields, "lost", MAX_LOST)
        shot = _WallShot(
            hit=hit,
            pellets=_count(fields, "pellets", MAX_PELLETS),
            thickness=_bounded(fields, "thickness", MAX_WALL),
            gap=_bounded(fields, "gap", MAX_DISTANCE),
            lost=None if hit and traced != planned else lost,
        )
        distance = _bounded(fields, "distance", MAX_DISTANCE)
        key = (fields["weapon"], fields["ammo"], fields["armour"], planned, distance, wall)
        self.shots.setdefault(key, []).append(shot)

    def rows(self) -> list[dict[str, object]]:
        return [_wall_row(key, shots) for key, shots in sorted(self.shots.items())]


def _wall_row(key: tuple[str, str, str, str, float, int], shots: list[_WallShot]) -> dict[str, object]:
    weapon, ammo, armour, group, distance, wall = key
    counted = [shot.lost for shot in shots if shot.lost is not None]
    return {
        "weapon": weapon,
        "ammo": ammo,
        "armour": armour,
        "hitgroup": group,
        "distance": distance,
        "wall": wall,
        "thickness": round(statistics.median(shot.thickness for shot in shots), 4),
        "gap": round(statistics.median(shot.gap for shot in shots), 4) if wall else None,
        "shots": len(shots),
        "hits": sum(shot.hit for shot in shots),
        "misses": sum(not shot.hit for shot in shots),
        "mismatches": len(shots) - len(counted),
        "pellets": sorted(shot.pellets for shot in shots),
        "lost": statistics.median(counted) if counted else None,
    }


@dataclass(frozen=True)
class _SideShot:
    """One ``damage_side`` line; ``lost`` is None for a hit on another group than the planned one."""

    hit: bool
    pellets: int
    turned: float
    lost: float | None


@dataclass
class SideShots:
    """The ``damage_side`` lines read so far, by weapon, ammo, armour, planned group and distance."""

    shots: dict[tuple[str, str, str, str, float], list[_SideShot]] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        planned = _group(fields, "hitgroup")
        traced = NO_GROUP if fields["traced"] == NO_GROUP else _group(fields, "traced")
        hit = _result(fields) == "hit"
        _count(fields, "shot", MAX_LOST)
        lost = _bounded(fields, "lost", MAX_LOST)
        shot = _SideShot(
            hit=hit,
            pellets=_count(fields, "pellets", MAX_PELLETS),
            turned=_bounded(fields, "turned", 180.0),
            lost=None if hit and traced != planned else lost,
        )
        key = (
            fields["weapon"],
            fields["ammo"],
            fields["armour"],
            planned,
            _bounded(fields, "distance", MAX_DISTANCE),
        )
        self.shots.setdefault(key, []).append(shot)

    def rows(self) -> list[dict[str, object]]:
        return [_side_row(key, shots) for key, shots in sorted(self.shots.items())]


def _side_row(key: tuple[str, str, str, str, float], shots: list[_SideShot]) -> dict[str, object]:
    weapon, ammo, armour, group, distance = key
    counted = [shot.lost for shot in shots if shot.lost is not None]
    return {
        "weapon": weapon,
        "ammo": ammo,
        "armour": armour,
        "hitgroup": group,
        "distance": distance,
        "turned": round(statistics.median(shot.turned for shot in shots), 4),
        "shots": len(shots),
        "hits": sum(shot.hit for shot in shots),
        "misses": sum(not shot.hit for shot in shots),
        "mismatches": len(shots) - len(counted),
        "pellets": sorted(shot.pellets for shot in shots),
        "lost": statistics.median(counted) if counted else None,
    }


@dataclass
class Damage:
    """The damage lines read so far, by weapon, ammo, armour, planned hit group and distance."""

    lost: dict[tuple[str, str, str, str, float], list[float]] = field(default_factory=dict)
    mismatches: dict[tuple[str, str, str, str, float], int] = field(default_factory=dict)
    # The damage_shot, damage_wall and damage_side lines of the same run.
    shots: ShotCounts = field(default_factory=ShotCounts)
    walls: WallShots = field(default_factory=WallShots)
    sides: SideShots = field(default_factory=SideShots)

    def sections(self) -> dict[str, object]:
        """The ``damage_shots``, ``damage_walls`` and ``damage_sides`` sections, each only when the run logged its
        lines."""
        sections = {
            "damage_shots": self.shots.rows(),
            "damage_walls": self.walls.rows(),
            "damage_sides": self.sides.rows(),
        }
        return {name: rows for name, rows in sections.items() if rows}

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
