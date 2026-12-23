"""What each player reads off the model of an enemy it sees: the armour class and the weapon, both sometimes wrong.

The rule is level 0's (`mapgen.sim.level0loadout.misread_shift`). The read is drawn once for each sighting, at the range
where the enemy comes into sight, and stays while it stays in sight, so a longer look does not help. A new sighting
is a new draw, and so is the weapon when an enemy in sight takes another gun. A player remembers the last read of an
enemy that it no longer sees, also when that enemy changes its gun.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any, Final

import numpy as np

from mapgen.sim import guns, kit_values, level1guns, weapon_stats
from mapgen.sim.kits import kit_guns

# No other stream of the simulator that starts with the seed has this number.
GLANCE_STREAM: Final = 11
# The steps of the share of a list that a wrong weapon read keeps.
WEAPON_STEPS: Final = 1 << 20


def class_weapons(doc: Mapping[str, Any]) -> list[str]:
    """The primaries of the stock class kits that the simulator has a gun for: what a player may think it sees."""
    named = {str(row["primary"]) for row in doc["classes"].values() if row["primary"]}
    return sorted(named & set(guns.GUNS) & set(weapon_stats.load()["weapons"]))


@cache
def other_guns() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The played stats of each of `class_weapons` (W x `weapon_stats.LAYOUT`) and its weapon class (W names)."""
    table = weapon_stats.load()["weapons"]
    weapons = class_weapons(kit_values.load())
    stats = level1guns.vectors(weapons, kit_guns(weapons))
    return stats, np.array([table[w]["class"] for w in weapons])


def wrong_guns(weapons: Sequence[str]) -> tuple[Any, Any, Any]:
    """The stats of `class_weapons`, and for each row of the catalogue `weapons` the ones of another weapon class:
    their indexes, repeated to one length, and how many they are."""
    others, classes = other_guns()
    table = weapon_stats.load()["weapons"]
    # A gun that is not in the table (an empty hand) has no class: the wrong read can be any of them.
    kinds = [table[w]["class"] if w in table else None for w in weapons]
    wrong = [np.flatnonzero(classes != kind) for kind in kinds]
    return others, np.stack([np.resize(o, len(others)) for o in wrong]), np.array([len(o) for o in wrong])
