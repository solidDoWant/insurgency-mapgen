"""What each player reads off the model of an enemy it sees: the armour class and the weapon, both sometimes wrong.

The rule is level 0's (`mapgen.sim.level0loadout.misread_shift`). The read is drawn once for each sighting, at the range
where the enemy comes into sight, and stays while it stays in sight, so a longer look does not help. A new sighting
is a new draw, and so is the weapon when an enemy in sight takes another gun. A player remembers the last read of an
enemy that it no longer sees, also when that enemy changes its gun.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache, cached_property
from typing import Any, Final

import numpy as np

from mapgen.sim import guns, kit_values, level1guns, weapon_stats
from mapgen.sim.kits import kit_guns
from mapgen.sim.level0loadout import ARMOUR_CLASSES, misread_shift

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


class EnemyGlances:
    """R x A x A (round, looker, seen): how far off each player's last read of each enemy is."""

    def __init__(
        self, rounds: int, agents: int, weapons: Sequence[str], seed: int, *, armour: Any, weapon: Any
    ) -> None:
        """`armour` and `weapon` are the chances of a wrong read at the far range (`Level1Config.armour_misread` and
        `weapon_misread`, one number or 1 x A x 1); `weapons` is the weapon of each row of the gun catalogue."""
        size = (rounds, agents, agents)
        self.seed, self.weapons = seed, list(weapons)
        self.armour_most, self.weapon_most = armour, weapon
        self.in_sight = np.zeros(size, bool)
        # The catalogue row of the gun last seen in the hand of each enemy.
        self.held = np.zeros(size, np.int32)
        # Places round the ring of classes from the true one; 0 is a right read.
        self.armour_shift = np.zeros(size, np.int32)
        # 0: the true weapon. Else 1 plus a share (in `WEAPON_STEPS`) of the list of weapons of another class (`kits`).
        self.weapon_shift = np.zeros(size, np.int32)

    @cached_property
    def _wrong_guns(self) -> tuple[Any, Any, Any]:
        return wrong_guns(self.weapons)

    def watch(
        self,
        tick: int,
        sees: np.ndarray[Any, Any],
        positions: np.ndarray[Any, Any],
        held: np.ndarray[Any, Any],
    ) -> None:
        """Draw the read of every sighting that begins at `tick`: `sees` is R x A x A, `positions` R x A x 3 and `held`
        R x A, the catalogue row of the gun in each agent's hand."""
        fresh = sees & ~self.in_sight
        other = fresh | (sees & (self.held != held[:, None, :]))
        self.in_sight = sees.copy()
        self.held = np.where(sees, held[:, None, :], self.held)
        if not other.any():
            return
        distance = np.linalg.norm(positions[:, :, None] - positions[:, None, :], axis=-1)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, GLANCE_STREAM, tick]))
        # The rounds come first, so a round draws the same in a batch of any size.
        draws = np.moveaxis(rng.random((*fresh.shape, 4)), -1, 0)
        wrong, which = draws[:2], draws[2:]
        places = 1 + (which[0] * (len(ARMOUR_CLASSES) - 1)).astype(np.int32)
        armour = np.asarray(misread_shift(wrong[0], places, distance, self.armour_most))
        # A share of the list, so one draw serves agents whose lists have other lengths (`kits`).
        shares = 1 + (which[1] * WEAPON_STEPS).astype(np.int32)
        weapon = np.asarray(misread_shift(wrong[1], shares, distance, self.weapon_most))
        self.armour_shift = np.where(fresh, armour, self.armour_shift)
        self.weapon_shift = np.where(other, weapon, self.weapon_shift)

    def armour(self, worn: Any, players: Any, enemies: Any) -> np.ndarray[Any, Any]:
        """R x L x E: the armour class each of `players` (L) reads off each of `enemies` (R x L x E agents), from the
        class each agent wears (`worn`, R x A)."""
        rounds, looker = np.arange(len(enemies))[:, None, None], np.asarray(players)[None, :, None]
        return np.asarray((worn[rounds, enemies] + self.armour_shift[rounds, looker, enemies]) % len(ARMOUR_CLASSES))

    def guns(self, stats: Any, players: Any, enemies: Any) -> np.ndarray[Any, Any]:
        """R x L x E x `weapon_stats.LAYOUT`: the stats that each of `players` reads off the gun it last saw in the hand
        of each of `enemies`, from the stats of each catalogue row (`stats`). A wrong read is a class-kit weapon of
        another weapon class."""
        others, lists, counts = self._wrong_guns
        rounds, looker = np.arange(len(enemies))[:, None, None], np.asarray(players)[None, :, None]
        shift, held = self.weapon_shift[rounds, looker, enemies], self.held[rounds, looker, enemies]
        pick = np.maximum(shift - 1, 0).astype(np.int64) * counts[held] // WEAPON_STEPS
        return np.where((shift > 0)[..., None], others[lists[held, pick]], stats[held])
