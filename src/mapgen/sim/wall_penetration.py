"""A round going through thin world surfaces, by the engine's penetration rule (``docs/dev/bullet-penetration.md``).

The rule keeps a penetration value ``P`` that starts at 0 and only grows. At each surface the round hits:

1. The power left is the ammo's ``PenetrationPower`` curve at the distance from the shooter to the hit, minus ``P``.
   A power left of 0 or less stops the round.
2. The cost per unit is the player block's ``damage/bulletpenetrationpower/<material>`` (the block's
   ``damage/default_penetration_power`` for a material not in the table). Wood pays half.
3. The use is the cost times the thickness (entry to exit). A use above the power left stops the round. Else the
   use is added to ``P`` and the round goes on from the exit.

The damage of a round that came through is scaled by the ammo's ``PenetrationDamage`` curve read at ``P`` (1 for an
ammo without that curve).

The thickness and the material of a surface are inputs: the collision mesh holds neither. A surface thicker than
``damage/max_penetration_distance`` stops the round here; the engine's rule for a round that finds no exit in that
distance is not read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from mapgen.sim.bullet_damage import _cells, _points, curve_damage

_MATERIAL: Final = "damage/bulletpenetrationpower/"
_DEFAULT_COST: Final = "damage/default_penetration_power"
_MAX_DISTANCE: Final = "damage/max_penetration_distance"
WOOD: Final = "char_tex_wood"
# The engine halves the cost of a wood surface.
WOOD_FACTOR: Final = 0.5


@dataclass(frozen=True)
class Surface:
    """A world surface on the round's way: its material (``char_tex_*``, any case), the distance from the shooter
    to the entry point, and the thickness from the entry to the exit point (game units)."""

    material: str
    distance: float
    thickness: float


@dataclass(frozen=True)
class Passage:
    """What a round does along its surfaces: `stopped_at` is the index of the surface that stopped it (``None``:
    it came through all of them), `value` is the penetration value ``P`` it carries, and `damage_factor` is the
    ``PenetrationDamage`` curve at that value."""

    stopped_at: int | None
    value: float
    damage_factor: float


def cost_per_unit(player: Mapping[str, float], material: str) -> float:
    """The power one unit of ``material`` takes from a round."""
    name = material.lower()
    cost = player.get(f"{_MATERIAL}{name}", player.get(_DEFAULT_COST))
    if cost is None:
        raise ValueError(f"the player block sets no cost for {material} and no default")
    return cost * WOOD_FACTOR if name == WOOD else cost


def pass_through(ammo: Mapping[str, float], player: Mapping[str, float], surfaces: Sequence[Surface]) -> Passage:
    """The `Passage` of one round of ``ammo`` (the cells of its ammo block) through ``surfaces`` in order, with the
    cells of the player block."""
    power = _points(ammo, "penetrationpower/")
    scale = _points(ammo, "penetrationdamage/")
    longest = player.get(_MAX_DISTANCE)
    value = 0.0
    for index, surface in enumerate(surfaces):
        left = curve_damage(power, surface.distance) - value if power else float("inf")
        too_thick = longest is not None and surface.thickness > longest
        use = cost_per_unit(player, surface.material) * surface.thickness
        if left <= 0 or too_thick or use > left:
            return Passage(index, value, _factor(scale, value))
        value += use
    return Passage(None, value, _factor(scale, value))


def _factor(scale: Sequence[tuple[float, float]], value: float) -> float:
    return curve_damage(scale, value) if scale else 1.0


def passage(values: Mapping[str, object], weapon: str, surfaces: Sequence[Surface], theater: str = "tug") -> Passage:
    """`pass_through` for the ammo of ``weapon`` from the theater values."""
    ammo = _cells(values, "weapon_ammo", weapon, theater)
    player = _cells(values, "player", "player_settings", theater)
    return pass_through(ammo, player, surfaces)
