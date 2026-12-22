"""Bullet damage from the theater values: the ammo damage curve and the two hit-group factors.

The damage of one bullet is the ammo's ``damage`` curve at the distance d from the start of the shot to the
point the bullet hits. It is constant before the first point and after the last point, and linear in d between
two points. The curve and both hit-group tables come from the committed theater values
(`mapgen.sim.theater_values`); nothing here is fitted.

Two tables scale a hit by hit group: the ammo's ``DamageHitgroups`` and the player's ``DamageHitgroups``.
`hit` returns them as separate factors; a theater that leaves a table unset gives ``None`` for that factor.
`health_lost` combines them as the engine measurement confirmed (``mapgen.build.theater_compare``): the curve
damage times both factors, capped at a spawn's full health, then rounded as ``CINSPlayer::OnTakeDamage`` does
(add 0.5 and truncate). A target in armour also takes the armour's hit-group factor (1 when the gear lists no
such group) and the ammo's ``PenetrationDamage`` curve read at the armour's ``penetration_power_loss`` (0 when
unset; no curve is a factor of 1). A bullet whose ``PenetrationPower`` at the distance does not exceed that loss
is stopped and takes nothing. The engine damage runs on both theaters confirm this rule
(``mapgen.build.theater_compare``).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from mapgen.sim import guns, theater_values

HIT_GROUPS: Final = ("head", "chest", "stomach", "leftarm", "rightarm", "leftleg", "rightleg")
_CURVE: Final = "damage/"
_AMMO_GROUPS: Final = "damagehitgroups/hitgroup_"
_PLAYER_GROUPS: Final = "damage/damagehitgroups/hitgroup_"
_GEAR_GROUPS: Final = "damagehitgroups/hitgroup_"
_PENETRATION_DAMAGE: Final = "penetrationdamage/"
_PENETRATION_POWER: Final = "penetrationpower/"
_PENETRATION_LOSS: Final = "penetration_power_loss"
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


def health_taken(damage: Any, xp: Any = np) -> Any:
    """The whole health points one bullet takes, from its damage with every factor already in it (distance, bodies and
    walls passed, hit group, ammunition, armour): at most a full health, rounded once as the engine rounds (add 0.5,
    truncate). `xp` is NumPy or `jax.numpy`. Every level's bullets end here."""
    return xp.floor(xp.minimum(damage, FULL_HEALTH) + 0.5)


def _cells(values: Mapping[str, object], section: str, definition: str, theater: str) -> dict[str, float]:
    """The set keys of one definition. The TUG ammo of a weapon the values file has no row for (the pistols) comes from
    the stat table, which the same theater gave."""
    rows = values["rows"]
    assert isinstance(rows, list)
    out: dict[str, float] = {}
    for row in rows:
        if (row["section"], row["definition"]) == (section, definition):
            cell = row[theater]
            if cell.get("state") == "set":
                out[str(row["key"])] = float(cell["value"])
    if not out and section == "weapon_ammo" and theater == "tug":
        table = guns.stat_table()
        ammo = table["weapons"].get(definition, {}).get("ammo")
        out = {str(k): float(v) for k, v in table["ammo"].get(ammo, {}).items()}
    return out


def _points(cells: Mapping[str, float], prefix: str) -> list[tuple[float, float]]:
    return sorted(
        (float(k[len(prefix) :]), v) for k, v in cells.items() if k.startswith(prefix) and k[len(prefix) :].isdigit()
    )


def ammo_curve(
    values: Mapping[str, object], weapon: str, theater: str = "stock", prefix: str = _CURVE
) -> list[tuple[float, float]]:
    """The (distance, value) points under ``prefix`` (the damage curve by default) of the ammo of ``weapon``."""
    return _points(_cells(values, "weapon_ammo", weapon, theater), prefix)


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


def health_lost(
    values: Mapping[str, object],
    weapon: str,
    group: str,
    distance: float,
    theater: str = "stock",
    *,
    armour: str | None = None,
) -> int:
    """The whole health points that one bullet of ``weapon`` takes from a target hit in ``group``.

    ``armour`` names the `player_gear` item the target wears (``None``: no armour).
    """
    ammo = _cells(values, "weapon_ammo", weapon, theater)
    player = _cells(values, "player", "player_settings", theater)
    if group not in HIT_GROUPS:
        raise ValueError(f"unknown hit group {group!r}")
    if f"{_AMMO_GROUPS}{group}" not in ammo or f"{_PLAYER_GROUPS}{group}" not in player:
        raise ValueError(f"the {theater} theater sets no hit-group factor for {weapon} {group}")
    gear = None if armour is None else _cells(values, "player_gear", armour, theater)
    return health_lost_cells(ammo, player, group, distance, gear)


def health_lost_cells(
    ammo: Mapping[str, float],
    player: Mapping[str, float],
    group: str,
    distance: float,
    gear: Mapping[str, float] | None = None,
) -> int:
    """`health_lost` over the key cells of one ammo, the player block and an optional gear item (keys as in
    the theater: ``damage/<distance>``, ``damagehitgroups/hitgroup_<group>``, ``penetrationpower/<x>``,
    ``penetrationdamage/<x>``, ``damage/damagehitgroups/hitgroup_<group>`` and ``penetration_power_loss``)."""
    if group not in HIT_GROUPS:
        raise ValueError(f"unknown hit group {group!r}")
    ammo_factor = ammo.get(f"{_AMMO_GROUPS}{group}")
    player_factor = player.get(f"{_PLAYER_GROUPS}{group}")
    if ammo_factor is None or player_factor is None:
        raise ValueError(f"no hit-group factor for {group}")
    damage = curve_damage(_points(ammo, _CURVE), distance) * ammo_factor * player_factor
    if gear is not None:
        loss = gear.get(_PENETRATION_LOSS, 0.0)
        power = _points(ammo, _PENETRATION_POWER)
        if power and curve_damage(power, distance) - loss <= 0:
            return 0
        scale = _points(ammo, _PENETRATION_DAMAGE)
        damage *= gear.get(f"{_GEAR_GROUPS}{group}", 1.0) * (curve_damage(scale, loss) if scale else 1.0)
    return int(health_taken(damage))


def committed_hit(weapon: str, group: str, distance: float, theater: str = "stock") -> Hit:
    """`hit` over the committed values file."""
    return hit(theater_values.load(), weapon, group, distance, theater)


__all__ = [
    "FULL_HEALTH",
    "HIT_GROUPS",
    "Hit",
    "ammo_curve",
    "committed_hit",
    "curve_damage",
    "health_lost",
    "health_lost_cells",
    "health_taken",
    "hit",
]
