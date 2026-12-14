"""Fire of a thrown molotov or incendiary: a burning area with a lifetime, a spread and damage in ticks.

The simulator plays fire only behind `ExplosiveFeatures.fire` (off by default; `mapgen.sim.jaxexplosives`). A
fire starts where its grenade goes off and burns for `FireValues.lifetime` seconds. Its radius starts at
`start_radius` and grows in a straight line to `radius` over `spread_seconds`. Every `tick_seconds` it deals
`damage * (1 - d / r)` to each living agent at distance d inside the current radius r (nothing at r and beyond;
armour does not reduce it), on the floor level, in the areas the blast table of the grenade reaches from the
fire's area. Fires of different grenades add up. The detonation hit is separate and not played for fire.

The values come from the TUG theater the server runs, through the committed values of
`mapgen.sim.theater_values` (`area_damage_facts`: each value with its theater file and key). The rules come
from the operator's reading of the server (the issue comment on the fire mechanics of the explosives: spread,
damage, armour and hearing). The sound level and the height are not from the theater: `SOURCES` says what each
one is.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from mapgen.sim import theater_values
from mapgen.sim.explosives import Fact, read_fact

# The fires one throw slot keeps burning at once; a new fire from a full slot replaces its oldest.
FIRE_RING: Final = 4
# The explosives that leave a burning area, with the theater key of each value (`FireValues` field names).
AREA_DAMAGE_KEYS: Final = {
    "lifetime": "areadamagetime",
    "tick_seconds": "areadamagefrequency",
    "start_radius": "areadamageminradius",
    "radius": "areadamagemaxradius",
    "spread_seconds": "areadamagegrowspeed",
    "damage": "areadamageamount",
}
# The server's entry theater, theater_tug_nvg_default.theater (#base theater_tug_39_medicbomber_12p_default.theater),
# sets AreaDamage* only for its white-phosphorus artillery rounds (grenade_m18_wp_us, grenade_m777_wp_us) and leaves
# the molotov and the AN-M14 alone, so the values of theater_tug_39_default_weapon.theater are the ones the server
# plays.
THEATER: Final = ("theater_tug_39_default_weapon.theater; the server's entry theater_tug_nvg_default.theater sets "
                  "AreaDamage* only for grenade_m18_wp_us and grenade_m777_wp_us")
OPERATOR: Final = "the operator's reading of the server (the fire mechanics comment on the explosives issue)"
SOURCES: Final = {
    **{name: f"{THEATER}: explosives/<definition>/{key}" for name, key in AREA_DAMAGE_KEYS.items()},
    "sound_db": f"{OPERATOR}: the fire loop is 75 dB, the level of its DetonateSound",
    "height": "interim estimate: how far above or below the floor the fire started on an agent still burns",
}


@dataclass(frozen=True)
class FireValues:
    """The numbers of one fire (`SOURCES` says where each one comes from)."""

    # The radius it grows to, and the one it starts at, in units; the seconds the growth takes.
    radius: float
    start_radius: float
    spread_seconds: float
    # The seconds it burns; the seconds between two ticks; the damage of a tick at the centre.
    lifetime: float
    tick_seconds: float
    damage: float
    # The sound level of the burning, dB, which sets how far a player hears it.
    sound_db: float = 75.0
    # An agent is burnt only within this many units of the floor the fire started on.
    height: float = 64.0

    def radius_at(self, seconds: float) -> float:
        """The radius `seconds` after ignition: the start radius at once, then a straight line to the full one."""
        grown = 1.0 if self.spread_seconds <= 0 else min(1.0, seconds / self.spread_seconds)
        return self.start_radius + grown * (self.radius - self.start_radius)

    def tick_damage(self, distance: float, seconds: float) -> float:
        """What one tick deals at `distance` from the centre, `seconds` after ignition."""
        radius = self.radius_at(seconds)
        return max(0.0, self.damage * (1.0 - distance / radius)) if radius > 0 else 0.0


def area_damage_facts(values: Mapping[str, object] | None = None) -> dict[str, dict[str, Fact]]:
    """For each explosive that leaves a burning area, its area-damage facts by `AREA_DAMAGE_KEYS` name, read from
    the TUG theater cell of the committed values; a key the theater leaves unset is absent."""
    document = theater_values.load() if values is None else values
    result: dict[str, dict[str, Fact]] = {}
    for definition in theater_values.AREA_DAMAGE_DEFINITIONS:
        result[definition] = {
            name: fact
            for name, key in AREA_DAMAGE_KEYS.items()
            if (fact := read_fact(document, "explosives", definition, key, "tug")) is not None
        }
    return result


def fire_values(facts: Mapping[str, Fact], **override: float) -> FireValues:
    """The fire values of one definition's `area_damage_facts` entry, with any value replaced by a keyword."""
    missing = sorted(set(AREA_DAMAGE_KEYS) - set(facts))
    if missing:
        raise ValueError(f"the theater holds no {', '.join(AREA_DAMAGE_KEYS[m] for m in missing)} for this fire")
    return FireValues(**{**{name: facts[name].value for name in AREA_DAMAGE_KEYS}, **override})
