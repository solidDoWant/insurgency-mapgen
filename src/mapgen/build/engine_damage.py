"""What the damage lane of an engine check measures, read from the theater the server plays.

The damage tries need ``weapon=ammo`` pairs and the armour items the target wears. The check takes one
weapon for each ammo type that a Security class can carry (the first by name, so the same theater gives the
same pairs) and that has a ``damage`` curve (a grenade, a rocket or a charge fires no bullet, so the try
could not equip or measure it), and the armour items from the theater's ``player_gear`` that scale a hit
group, or the items the request names. A weapon with no positive ``rounds_per_minute`` cycles by hand (a
bolt action or a pump), so its damage step takes longer and the plan gives it a longer cost.
"""

from __future__ import annotations

from collections.abc import Sequence

from mapgen.build.engine_check import DamageWork
from mapgen.build.theater import Record, Theater, records
from mapgen.build.theater_classes import allowed_weapons, security_slots, weapon_slots

AMMO_TYPE_FIELD = "ammo_clip/ammo_type"
HIT_GROUP_PREFIX = "damagehitgroups/"
DAMAGE_CURVE_PREFIX = "damage/"
RPM_FIELD = "rounds_per_minute"


def _name(record: Record, field: str) -> str | None:
    found = record.values.get(field)
    return found.value.lower() if found is not None and isinstance(found.value, str) else None


def damage_pairs(theater: Theater) -> tuple[tuple[str, str], ...]:
    """One ``(weapon, ammo)`` for each bullet ammo type of a weapon that a Security class can carry."""
    carried = frozenset().union(
        *(allowed_weapons(theater).get(t.lower(), frozenset()) for _, _, t in security_slots(theater))
    )
    ammo_names = {
        record.name
        for record in records(theater)["ammo"]
        if any(key.startswith(DAMAGE_CURVE_PREFIX) for key in record.values)
    }
    first: dict[str, str] = {}
    for record in sorted(records(theater)["weapons"], key=lambda record: record.name):
        ammo = _name(record, AMMO_TYPE_FIELD)
        if record.name in carried and ammo in ammo_names and ammo not in first:
            first[ammo] = record.name
    return tuple(sorted((weapon, ammo) for ammo, weapon in first.items()))


def gear_armour(theater: Theater) -> tuple[str, ...]:
    """The ``player_gear`` items that set a hit group factor, by name."""
    return tuple(
        sorted(
            record.name
            for record in records(theater)["player_gear"]
            if any(key.startswith(HIT_GROUP_PREFIX) for key in record.values)
        )
    )


def manual_weapons(theater: Theater) -> frozenset[str]:
    """The weapons of ``theater`` with no positive ``rounds_per_minute``: they cycle by hand."""
    manual = set()
    for record in records(theater)["weapons"]:
        found = record.values.get(RPM_FIELD)
        rpm = found.value if found is not None else None
        if not isinstance(rpm, int | float) or rpm <= 0:
            manual.add(record.name)
    return frozenset(manual)


def damage_work(theater: Theater, armour: Sequence[str] | None = None) -> DamageWork:
    """The damage lane of ``theater``; ``armour`` replaces the armour items the theater gives."""
    pairs = damage_pairs(theater)
    names = tuple(armour) if armour else gear_armour(theater)
    weapons = [weapon for weapon, _ in pairs]
    return DamageWork(pairs, names, weapon_slots(theater, weapons), manual_weapons(theater) & frozenset(weapons))
