"""What the damage lane of an engine check measures, read from the theater the server plays.

The damage tries need ``weapon=ammo`` pairs and the armour items the target wears. The check takes one
weapon for each ammo type that a Security class can carry (the first by name, so the same theater gives the
same pairs) and that has a ``damage`` curve (a grenade, a rocket or a charge fires no bullet, so the try
could not equip or measure it), and the armour items from the theater's ``player_gear`` that scale a hit
group, or the items the request names. A request may name its own ``weapon=ammo`` pairs instead, with the
distances and the shots of each try. A named weapon needs no class that carries it, because the plugin gives
it to the puppet; some theaters list only gear in their Security classes. A weapon with no positive
``rounds_per_minute`` cycles by hand (a bolt action or a pump), so its damage step takes longer and the plan
gives it a longer cost. A request for the wall tries takes no armour: the wall is the only difference
between them.
"""

from __future__ import annotations

from collections.abc import Sequence

from mapgen.build.engine_check import DamageWork, EngineCheckError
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


def requested_pairs(theater: Theater, entries: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """The ``(weapon, ammo)`` of each ``weapon=ammo`` entry of a request, checked against ``theater``: it
    must define both. The plugin gives the puppet the weapon, so no class has to carry it."""
    weapon_names = {record.name for record in records(theater)["weapons"]}
    ammo_names = {record.name for record in records(theater)["ammo"]}
    pairs = []
    for entry in entries:
        weapon, _, ammo = entry.lower().partition("=")
        if weapon not in weapon_names:
            raise EngineCheckError(f"the theater has no weapon {weapon!r}")
        if ammo not in ammo_names:
            raise EngineCheckError(f"the theater has no ammo {ammo!r} (give each entry as weapon=ammo)")
        pairs.append((weapon, ammo))
    if len({weapon for weapon, _ in pairs}) != len(pairs):
        raise EngineCheckError(f"the damage lane takes each weapon once: {list(entries)}")
    return tuple(sorted(pairs))


def damage_work(
    theater: Theater,
    armour: Sequence[str] | None = None,
    weapons_ammo: Sequence[str] = (),
    distances: Sequence[int] = (),
    shots: int | None = None,
    *,
    walls: bool = False,
) -> DamageWork:
    """The damage lane of ``theater``; ``armour`` replaces the armour items the theater gives and
    ``weapons_ammo`` (``weapon=ammo`` entries) its pairs. ``walls`` fires at the wall stations instead."""
    pairs = requested_pairs(theater, weapons_ammo) if weapons_ammo else damage_pairs(theater)
    names = tuple(armour) if armour else () if walls else gear_armour(theater)
    weapons = [weapon for weapon, _ in pairs]
    return DamageWork(
        pairs,
        names,
        weapon_slots(theater, weapons),
        manual_weapons(theater) & frozenset(weapons),
        tuple(sorted(set(distances))),
        shots,
        walls,
    )
