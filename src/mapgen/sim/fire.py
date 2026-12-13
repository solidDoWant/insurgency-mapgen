"""Fire of a thrown molotov or incendiary: a burning area with a lifetime, a spread and damage per second.

The simulator plays fire only behind `ExplosiveFeatures.fire` (off by default; `mapgen.sim.jaxexplosives`). A
fire starts where its grenade goes off. It burns for `FireValues.lifetime` seconds. Its radius grows in a
straight line from `start_radius` to `radius` over `spread_seconds`, and every living agent inside the radius
(on the floor level, in the areas the blast table of that radius reaches from the fire's area) loses
`damage_per_second` health a second. Fires of different grenades add up.

Where each value comes from, in `SOURCES`:

* The radius is read from the stock theater (`detonatedamageradius` of the grenade's definition), and the
  fuse is the grenade's own (`fusetime`; 0 for a molotov, which goes off on impact, and 1.8 for the incendiary).
* The lifetime, the spread, the damage per second and the sound level are **interim**: the server's theater holds
  them in its `areadamage*` keys (burn time 15 s here, not the stock theater's 24 s), and they replace the
  estimates below once they are read from it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from mapgen.sim.explosives import Fact

# The fires one throw slot keeps burning at once; a new fire from a full slot replaces its oldest.
FIRE_RING: Final = 4
THEATER: Final = "the stock theater"
INTERIM: Final = "interim estimate, pending the server theater's areadamage* values"
SOURCES: Final = {
    "radius": f"{THEATER}: explosives/<definition>/detonatedamageradius",
    "lifetime": INTERIM,
    "start_radius": INTERIM,
    "spread_seconds": INTERIM,
    "damage_per_second": (
        f"{INTERIM}; the theater's detonatedamage of the molotov (100) is its impact damage and is not read here. "
        "Armour does not reduce burn damage, which is interim too"
    ),
    "sound_db": INTERIM,
    "height": INTERIM,
}


@dataclass(frozen=True)
class FireValues:
    """The numbers of one fire. `radius` is read from the theater; the rest are interim (`SOURCES`)."""

    radius: float
    lifetime: float = 7.0
    start_radius: float = 60.0
    spread_seconds: float = 2.0
    damage_per_second: float = 20.0
    # The sound level of the burning, dB, which sets how far a player hears it.
    sound_db: float = 70.0
    # An agent is burnt only within this many units of the floor the fire started on.
    height: float = 64.0


def fire_values(facts: Mapping[str, Fact], **interim: float) -> FireValues:
    """The fire values of a grenade definition's `explosive_facts` entry (its theater radius), with any interim
    value replaced by a keyword."""
    if "radius" not in facts:
        raise ValueError("the theater holds no damage radius for this fire")
    return FireValues(radius=facts["radius"].value, **interim)
