"""What each player reads off the model of an enemy it sees: the armour class and the weapon, both sometimes wrong.

The rule is level 0's (`mapgen.sim.level0loadout.misread_shift`). The read is drawn once for each sighting, at the range
where the enemy comes into sight, and stays while it stays in sight, so a longer look does not help. A new sighting
is a new draw. A player remembers the last read of an enemy that it no longer sees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any, Final

import numpy as np

from mapgen.sim import guns, kit_values, weapon_stats
from mapgen.sim.kits import kit_guns, secondary_of
from mapgen.sim.level0loadout import ARMOUR_CLASSES, misread_shift

GLANCE_STREAM: Final = 8
# The steps of the share of a list that a wrong weapon read keeps.
_STEPS: Final = 1 << 20


def class_weapons(doc: Mapping[str, Any]) -> list[str]:
    """The primaries of the stock class kits that the simulator has a gun for: what a player may think it sees."""
    named = {str(row["primary"]) for row in doc["classes"].values() if row["primary"]}
    return sorted(named & set(guns.GUNS) & set(weapon_stats.load()["weapons"]))


@cache
def other_kits() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The kit block of each of `class_weapons` (W x `weapon_stats.KIT_WIDTH`) and its weapon class (W names)."""
    doc, stats = kit_values.load(), weapon_stats.load()
    weapons = class_weapons(doc)
    blocks = weapon_stats.played_kit_vectors(
        stats,
        weapons,
        kit_guns(weapons),
        bullet_damage=True,
        secondaries=[secondary_of(w, doc) for w in weapons],
    )
    return blocks, np.array([stats["weapons"][w]["class"] for w in weapons])


class EnemyGlances:
    """R x A x A (round, looker, seen): how far off each player's last read of each enemy is."""

    def __init__(self, rounds: int, weapons: Sequence[str], seed: int, armour: float, weapon: float) -> None:
        """`armour` and `weapon` are the chances of a wrong read at the far range (`Level1Config.armour_misread` and
        `weapon_misread`); `weapons` is what each agent carries."""
        size = (rounds, len(weapons), len(weapons))
        self.seed, self.weapons = seed, list(weapons)
        self.armour_most, self.weapon_most = armour, weapon
        self.in_sight = np.zeros(size, bool)
        # Places round the ring of classes from the true one; 0 is a right read.
        self.armour_shift = np.zeros(size, np.int32)
        # 0: the true weapon. Else 1 plus a share (in `_STEPS`) of the list of weapons of another class (`kits`).
        self.weapon_shift = np.zeros(size, np.int32)

    def watch(self, tick: int, sees: np.ndarray[Any, Any], positions: np.ndarray[Any, Any]) -> None:
        """Draw the read of every sighting that begins at `tick`: `sees` is R x A x A, `positions` R x A x 3."""
        fresh = sees & ~self.in_sight
        self.in_sight = sees.copy()
        if not fresh.any():
            return
        distance = np.linalg.norm(positions[:, :, None] - positions[:, None, :], axis=-1)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, GLANCE_STREAM, tick]))
        # The rounds come first, so a round draws the same in a batch of any size.
        draws = np.moveaxis(rng.random((*fresh.shape, 4)), -1, 0)
        wrong, which = draws[:2], draws[2:]
        places = 1 + (which[0] * (len(ARMOUR_CLASSES) - 1)).astype(np.int32)
        armour = np.asarray(misread_shift(wrong[0], places, distance, self.armour_most))
        # A share of the list, so one draw serves agents whose lists have other lengths (`kits`).
        shares = 1 + (which[1] * _STEPS).astype(np.int32)
        weapon = np.asarray(misread_shift(wrong[1], shares, distance, self.weapon_most))
        self.armour_shift = np.where(fresh, armour, self.armour_shift)
        self.weapon_shift = np.where(fresh, weapon, self.weapon_shift)

    def armour(self, worn: Any, players: Any, enemies: Any) -> np.ndarray[Any, Any]:
        """R x L x E: the armour class each of `players` (L) reads off each of `enemies` (R x L x E agents), from the
        class each agent wears (`worn`, R x A)."""
        rounds, looker = np.arange(len(enemies))[:, None, None], np.asarray(players)[None, :, None]
        return np.asarray((worn[rounds, enemies] + self.armour_shift[rounds, looker, enemies]) % len(ARMOUR_CLASSES))

    def kits(self, true: Any, players: Any, enemies: Any) -> np.ndarray[Any, Any]:
        """R x L x E x `weapon_stats.KIT_WIDTH`: the kit block each of `players` reads off each of `enemies`, from the
        block of each agent (`true`, A x width). A wrong read is the block of a class-kit weapon of another weapon
        class."""
        blocks, classes = other_kits()
        table = weapon_stats.load()["weapons"]
        others = [np.flatnonzero(classes != table[w]["class"]) for w in self.weapons]
        counts = np.array([len(o) for o in others])
        lists = np.stack([np.resize(o, len(blocks)) for o in others])
        rounds, looker = np.arange(len(enemies))[:, None, None], np.asarray(players)[None, :, None]
        shift = self.weapon_shift[rounds, looker, enemies]
        pick = np.maximum(shift - 1, 0).astype(np.int64) * counts[enemies] // _STEPS
        return np.where((shift > 0)[..., None], blocks[lists[enemies, pick]], true[enemies])
