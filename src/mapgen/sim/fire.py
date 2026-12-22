"""Fire of a thrown molotov or incendiary: a burning area with a lifetime, a spread and damage in ticks.

The simulator plays fire only behind `ExplosiveFeatures.fire` (off by default; `mapgen.sim.jaxexplosives`). A
fire starts where its grenade goes off and burns for `FireValues.lifetime` seconds. The grenade first hits once like
a blast (`burst_damage`, `burst_radius`), as burn damage. Its radius starts at `start_radius` and grows in a straight
line to `radius` over `spread_seconds`. Every `tick_seconds`, the first time one period after the start, it deals
`damage * (1 - d / r)` to each living agent at distance d inside the current radius r (nothing at r and beyond;
armour does not reduce it). The game deals both with `CINSRules::RadiusDamage`, as it does a blast. So d goes from
1 unit above the fire to the agent's eye, and cover protects as it does from a blast. Fires of different grenades
add up.

With `ExplosiveFeatures.player_burn` (off by default, and off at every level: the simulator plays the game and no
server plugin) a player the fire hurts also burns, by the rules of the server's `gg2_burn` plugin: each hit
adds a flame that lasts `FLAME_SECONDS`; every flame deals `FLAME_DAMAGE` each `FLAME_TICK_SECONDS`, also after
the player has left the fire; going prone puts every flame out at once; and every `SPREAD_SECONDS` a burning
player sets every other living player within `SPREAD_RADIUS` that is not prone alight (another flame each).
Armour has no effect. Who gets a flame kill is not in the plugin, so it is credited to nobody.

The values come from the TUG theater the server runs, through the committed values of
`mapgen.sim.theater_values` (`area_damage_facts`: each value with its theater file and key). The rules come
from the operator's reading of the server (the issue comment on the fire mechanics of the explosives: spread,
damage, armour and hearing). The sound level is not from the theater: `SOURCES` says what each one is.
"""

from __future__ import annotations

import math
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
THEATER: Final = (
    "theater_tug_39_default_weapon.theater; the server's entry theater_tug_nvg_default.theater sets "
    "AreaDamage* only for grenade_m18_wp_us and grenade_m777_wp_us"
)
OPERATOR: Final = "the operator's reading of the server (the fire mechanics comment on the explosives issue)"
SOURCES: Final = {
    **{name: f"{THEATER}: explosives/<definition>/{key}" for name, key in AREA_DAMAGE_KEYS.items()},
    "sound_db": f"{OPERATOR}: the fire loop is 75 dB, the level of its DetonateSound",
    "burst_damage": "the theater's DetonateDamage of the explosive, dealt once when it goes off (static read)",
    "burst_radius": "the theater's DetonateDamageRadius of the explosive",
}


# The burn of a player, from the `gg2_burn` plugin (`/workspace/ref/tug2/plugins/sourcemod/scripting/gg2_burn.sp`,
# read only, never committed) and the operator's reading of it (the comment on the fire mechanics of the explosives).
# Seconds a flame lasts: `IgniteEntity(client, 7.0)` in `Event_PlayerHurt` (line 130) and `Timer_SpreadBurn` (line 185).
FLAME_SECONDS: Final = 7.0
# Health one flame takes per flame-damage tick: `damage = 0.5` in `OnTakeDamage` (line 152); flames stack.
FLAME_DAMAGE: Final = 0.5
# Seconds between two flame-damage ticks. Interim: not measured yet (the engine's burn tick, unknown here).
FLAME_TICK_SECONDS: Final = 0.5
# Seconds between spreads, and the distance a spread reaches: `CreateTimer(1.0, ...)` in `OnMapStart` (line 57) and
# `fDistance > 95.0` in `Timer_SpreadBurn` (line 183). A prone target is skipped (`nStance == 2`, line 179).
SPREAD_SECONDS: Final = 1.0
SPREAD_RADIUS: Final = 95.0
BURN_SOURCES: Final = {
    "flame_seconds": f"gg2_burn.sp lines 130 and 185 (IgniteEntity 7.0); {OPERATOR}",
    "flame_damage": f"gg2_burn.sp line 152 (damage = 0.5 per flame); {OPERATOR}",
    "flame_tick_seconds": "interim: the flame-damage tick rate is not measured",
    "spread": f"gg2_burn.sp lines 57, 167-186 (every 1 s, 95 units, both teams, skip prone); {OPERATOR}",
    "prone": f"gg2_burn.sp lines 74 and 81 (a prone player's flame lifetime is set to 0); {OPERATOR}",
    "armour": f"gg2_burn.sp lines 44-46 and 173-175 (the fire-armour check is commented out); {OPERATOR}",
    "death": "gg2_burn.sp lines 104-110 (a death sets the flame lifetime to 0)",
    "flame_places": "a bound for the state's width (`flame_places`), not a game value",
    "kill_credit": (
        "GAP: the plugin does not say who gets the kill (`IgniteEntity` passes no attacker, lines 88-94, 130, 185)"
    ),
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
    # The one hit when the grenade goes off: its damage at the centre and its radius (0: no hit).
    burst_damage: float = 0.0
    burst_radius: float = 0.0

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


def fire_values(facts: Mapping[str, Fact], blast: Mapping[str, Fact] | None = None, **override: float) -> FireValues:
    """The fire values of one definition's `area_damage_facts` entry, with any value replaced by a keyword. `blast` is
    the definition's entry of `explosive_facts`, for the hit when the grenade goes off (None: no such hit)."""
    missing = sorted(set(AREA_DAMAGE_KEYS) - set(facts))
    if missing:
        raise ValueError(f"the theater holds no {', '.join(AREA_DAMAGE_KEYS[m] for m in missing)} for this fire")
    burst = {} if blast is None else {"burst_damage": blast["damage"].value, "burst_radius": blast["radius"].value}
    return FireValues(**{**{name: facts[name].value for name in AREA_DAMAGE_KEYS}, **burst, **override})


def flame_places(tick_seconds: float) -> int:
    """How many flames one player can hold at once from a fire that hits every `tick_seconds`: the hits in
    `FLAME_SECONDS`, one more for a hit that falls on the edge of a simulation tick."""
    return math.ceil(FLAME_SECONDS / tick_seconds) + 1


def _default_flame_places() -> int:
    """The flame places of the theater's own fires: the most of any fire that has all its values."""
    every = [
        fire_values(facts).tick_seconds for facts in area_damage_facts().values() if set(AREA_DAMAGE_KEYS) <= set(facts)
    ]
    return max(flame_places(e) for e in every)


# The flame places of the stock fires; the scale of the learner's own flame count.
MAX_FLAMES: Final = _default_flame_places()
