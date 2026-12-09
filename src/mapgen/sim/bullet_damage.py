"""Bullet damage from the theater values: the ammo damage curve and the two hit-group factors.

The damage of one bullet is the ammo's ``damage`` curve at the distance d from the start of the shot to the
point the bullet hits. It is constant before the first point and after the last point, and linear in d between
two points. The curve and both hit-group tables come from the committed theater values
(`mapgen.sim.theater_values`); nothing here is fitted.

Two tables scale a hit by hit group: the ammo's ``DamageHitgroups`` and the player's ``DamageHitgroups``.
`hit` returns them as separate factors; a theater that leaves a table unset gives ``None`` for that factor.
`health_lost` combines them as the engine measurement confirmed (``mapgen.build.theater_compare``): the curve
damage times both factors, capped at a spawn's full health, then rounded as ``CINSPlayer::OnTakeDamage`` does
(add 0.5 and truncate). It covers a target with no armour: an armour plate also scales the damage by the ammo's
``PenetrationDamage`` curve, which the values file does not hold.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from mapgen.sim import theater_values

HIT_GROUPS: Final = ("head", "chest", "stomach", "leftarm", "rightarm", "leftleg", "rightleg")
_CURVE: Final = "damage/"
_AMMO_GROUPS: Final = "damagehitgroups/hitgroup_"
_PLAYER_GROUPS: Final = "damage/damagehitgroups/hitgroup_"
# The server sets each spawn's health and max health to 100.
FULL_HEALTH: Final = 100.0


@dataclass(frozen=True)
class Hit:
    """One bullet hit: the curve damage and each table's factor for the hit group (``None``: not set)."""

    curve_damage: float
    ammo_factor: float | None
    player_factor: float | None


def curve_damage(points: Sequence[tuple[float, float]], distance: float) -> float:
    """The curve at ``distance``: flat outside the first and last points, linear between points."""
    if not points:
        raise ValueError("the damage curve has no points")
    ordered = sorted(points)
    if distance <= ordered[0][0]:
        return ordered[0][1]
    for (d0, v0), (d1, v1) in itertools.pairwise(ordered):
        if distance <= d1:
            return v0 + (v1 - v0) * (distance - d0) / (d1 - d0)
    return ordered[-1][1]


def _cells(values: Mapping[str, object], section: str, definition: str, theater: str) -> dict[str, float]:
    rows = values["rows"]
    assert isinstance(rows, list)
    out: dict[str, float] = {}
    for row in rows:
        if (row["section"], row["definition"]) == (section, definition):
            cell = row[theater]
            if cell.get("state") == "set":
                out[str(row["key"])] = float(cell["value"])
    return out


def ammo_curve(values: Mapping[str, object], weapon: str, theater: str = "stock") -> list[tuple[float, float]]:
    """The (distance, damage) points of the ammo of ``weapon``, sorted by distance."""
    cells = _cells(values, "weapon_ammo", weapon, theater)
    points = [
        (float(k[len(_CURVE) :]), v) for k, v in cells.items() if k.startswith(_CURVE) and k[len(_CURVE) :].isdigit()
    ]
    return sorted(points)


def hit(values: Mapping[str, object], weapon: str, group: str, distance: float, theater: str = "stock") -> Hit:
    """The damage of one bullet of ``weapon`` that hits ``group`` at ``distance``, as separate parts."""
    if group not in HIT_GROUPS:
        raise ValueError(f"unknown hit group {group!r}")
    ammo = _cells(values, "weapon_ammo", weapon, theater)
    player = _cells(values, "player", "player_settings", theater)
    return Hit(
        curve_damage(ammo_curve(values, weapon, theater), distance),
        ammo.get(f"{_AMMO_GROUPS}{group}"),
        player.get(f"{_PLAYER_GROUPS}{group}"),
    )


def health_lost(values: Mapping[str, object], weapon: str, group: str, distance: float, theater: str = "stock") -> int:
    """The whole health points that one bullet of ``weapon`` takes from an unarmoured target hit in ``group``."""
    parts = hit(values, weapon, group, distance, theater)
    if parts.ammo_factor is None or parts.player_factor is None:
        raise ValueError(f"the {theater} theater sets no hit-group factor for {weapon} {group}")
    damage = min(parts.curve_damage * parts.ammo_factor * parts.player_factor, FULL_HEALTH)
    return math.floor(damage + 0.5)


def committed_hit(weapon: str, group: str, distance: float, theater: str = "stock") -> Hit:
    """`hit` over the committed values file."""
    return hit(theater_values.load(), weapon, group, distance, theater)


__all__ = ["FULL_HEALTH", "HIT_GROUPS", "Hit", "ammo_curve", "committed_hit", "curve_damage", "health_lost", "hit"]
