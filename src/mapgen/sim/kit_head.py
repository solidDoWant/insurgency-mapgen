"""What a model that chooses a kit sees, and which choices are legal: the input layout of the kit head.

The head buys one item at a time from a list of rows, or says "done". The gear that changes weapon slots comes first.
After "done" the slots have their capacity for good, and the head fills them. A row that no longer fits, that the class
may not buy or that costs more than the points left is masked.

Nothing here says "primary" or "secondary". The slots are rows with a capacity, in the order of the theater, and each
item row points at the slot it fills. A theater that moves a weapon type to another slot moves only these pointers. The
names of the items stay on the host (`KitChoice.items`); the model gets their stats.

`KitChoice` runs on the host, once for each new life or resupply. It is no part of the 10 Hz step. No model reads this
layout yet: the drawn kits of `mapgen.sim.kit_draw` stand in for it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Final

import numpy as np

from mapgen.build.theater import WEAPON_SLOTS
from mapgen.sim import kit_draw, live_classes, weapon_slots, weapon_stats
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, Pool

DONE: Final = 0  # the first row of every list
KINDS: Final = ("done", "gear", "gun", "explosive", "upgrade")
MAX_ROWS: Final = 384
_BUDGET: Final = float(kit_draw.BUDGET_RANGE[1])
_COUNT: Final = 4.0
SLOT_FIELDS: Final = ("capacity", "filled")
ITEM_FIELDS: Final = (
    *(f"kind_{k}" for k in KINDS),
    "cost",
    "held",  # how many of it the kit has
    *(f"change_{i}" for i in range(len(WEAPON_SLOTS))),  # what a gear item adds to each slot row
    *weapon_stats.ARMOUR_LAYOUT,
    # Of a gun; of an upgrade, those of its gun with it.
    *weapon_stats.LAYOUT,
)
LAYOUT: Final = {"slots": SLOT_FIELDS, "items": ITEM_FIELDS, "rows": MAX_ROWS, "budget_scale": _BUDGET, "version": 1}


@dataclass(frozen=True)
class Item:
    """One thing to buy. `gun` is the place in the kit's gun list that an upgrade goes on, -1 for other items."""

    kind: str
    name: str
    gun: int = -1


@dataclass(frozen=True)
class KitInput:
    """The arrays of one choice. S weapon slots, N = `MAX_ROWS` items."""

    slots: np.ndarray[Any, Any]  # S x `SLOT_FIELDS`
    items: np.ndarray[Any, Any]  # N x `ITEM_FIELDS`
    item_slot: np.ndarray[Any, Any]  # N, the slot row that the item fills, -1 for none
    mask: np.ndarray[Any, Any]  # N, true for a legal choice
    budget: np.ndarray[Any, Any]  # 2: the round's supply points and the points left


@dataclass(frozen=True)
class KitChoice:
    """A kit while the head builds it. `take` gives the next state; nothing changes in place."""

    pool: Pool
    team: str
    template: str
    budget: int
    gear: tuple[str, ...] = ()
    guns: tuple[DrawnGun, ...] = ()
    explosives: tuple[str, ...] = ()
    filling: bool = False  # the gear that changes slots is settled
    finished: bool = False
    # The stat vector of each gun seen so far, shared by the states of one kit.
    _vectors: dict[DrawnGun, np.ndarray[Any, Any]] = field(default_factory=dict, compare=False, repr=False)

    def kit(self) -> DrawnKit:
        order = {name: i for i, name in enumerate(WEAPON_SLOTS)}
        guns = sorted(self.guns, key=lambda g: order[weapon_slots.slot_of(self.pool.slots, g.weapon)])
        kit = DrawnKit(
            template=self.template,
            team=self.team,
            guns=tuple(guns),
            explosives=tuple(sorted(Counter(self.explosives).items())),
            gear=tuple(sorted(self.gear)),
            class_tools=self.pool.legal(self.team, self.template).tools,
        )
        return replace(kit, cost=kit_draw.kit_cost(self.pool, kit))

    @cached_property
    def items(self) -> tuple[Item, ...]:
        """The item of each row, `DONE` first, then by kind and cost."""
        legal = self.pool.legal(self.team, self.template)
        found = [Item("gear", n) for names in legal.gear.values() for n in names]
        found += [Item("gun", n) for names in legal.guns.values() for n in names]
        found += [Item("explosive", n) for n in (*legal.launchers, *legal.grenades)]
        for i, gun in enumerate(self.guns):
            found += [Item("upgrade", n, i) for names in legal.upgrades[gun.weapon].values() for n in names]
        found.sort(key=lambda item: (KINDS.index(item.kind), item.gun, self._cost(item), item.name))
        if len(found) >= MAX_ROWS:
            raise kit_draw.KitDrawError(f"{self.template} has {len(found)} items to buy; a list holds {MAX_ROWS - 1}")
        return (Item("done", "done"), *found)

    def _cost(self, item: Item) -> int:
        kinds = {"gear": "gear", "gun": "weapon", "explosive": "weapon", "upgrade": "weapon_upgrade"}
        return self.pool.cost(kinds[item.kind], item.name)

    def _changes_slots(self, item: Item) -> bool:
        return item.kind == "gear" and any(self.pool.slots["gear"][item.name]["weapon_slots"].values())

    def _with(self, item: Item) -> KitChoice:
        if item.kind == "gear":
            return replace(self, gear=(*self.gear, item.name))
        if item.kind == "gun":
            return replace(self, guns=(*self.guns, DrawnGun(item.name)))
        if item.kind == "explosive":
            return replace(self, explosives=(*self.explosives, item.name))
        gun = self.guns[item.gun]
        better = DrawnGun(gun.weapon, (*gun.upgrades, item.name))
        return replace(self, guns=(*self.guns[: item.gun], better, *self.guns[item.gun + 1 :]))

    def _may(self, item: Item) -> bool:
        """Whether the item can come next: gear that changes slots before "done", everything else after it."""
        if self._changes_slots(item) == self.filling or self._cost(item) > self.budget - self.kit().cost:
            return False
        return not kit_draw.problems(self.pool, self._with(item).kit(), self.budget)

    def take(self, row: int) -> KitChoice:
        """The state after the choice `row`. "Done" ends the gear that changes slots, then the kit."""
        if self.finished:
            raise kit_draw.KitDrawError("the kit is finished")
        if row == DONE:
            return replace(self, filling=True, finished=self.filling)
        if not 0 < row < len(self.items) or not self._may(self.items[row]):
            raise kit_draw.KitDrawError(f"row {row} is no legal choice")
        return self._with(self.items[row])

    def input(self) -> KitInput:
        """What the model sees now."""
        pool, kit = self.pool, self.kit()
        filled = Counter(weapon_slots.slot_of(pool.slots, w) for w in kit.weapons())
        capacity = weapon_slots.capacities(pool.slots, self.gear)
        slots = np.asarray([[capacity[s] / _COUNT, filled[s] / _COUNT] for s in WEAPON_SLOTS], np.float32)
        items = np.zeros((MAX_ROWS, len(ITEM_FIELDS)), np.float32)
        item_slot, mask = np.full(MAX_ROWS, -1, np.int32), np.zeros(MAX_ROWS, bool)
        mask[DONE] = not self.finished
        items[DONE, KINDS.index("done")] = 1
        stats_at, armour_at = len(ITEM_FIELDS) - len(weapon_stats.LAYOUT), ITEM_FIELDS.index("cost") + 2
        held = Counter([*kit.weapons(), *self.gear])
        for i, item in enumerate(self.items[1:], start=1):
            mask[i] = not self.finished and self._may(item)
            row = items[i]
            row[KINDS.index(item.kind)] = 1
            row[armour_at - 2] = self._cost(item) / _BUDGET
            row[armour_at - 1] = held[item.name] / _COUNT
            if item.kind == "gear":
                change = pool.slots["gear"][item.name]["weapon_slots"]
                row[armour_at : armour_at + len(WEAPON_SLOTS)] = [change.get(s, 0) / _COUNT for s in WEAPON_SLOTS]
                if item.name in pool.stats["gear"]:
                    at = armour_at + len(WEAPON_SLOTS)
                    row[at:stats_at] = weapon_stats.armour_vector(pool.stats, item.name)
                continue
            weapon = self.guns[item.gun].weapon if item.kind == "upgrade" else item.name
            item_slot[i] = WEAPON_SLOTS.index(weapon_slots.slot_of(pool.slots, weapon))
            if item.kind == "gun":
                row[stats_at:] = self._vector(DrawnGun(weapon))
            elif item.kind == "upgrade":
                # An upgrade that does not fit shows the gun as it is.
                gun = self.guns[item.gun]
                row[stats_at:] = self._vector(DrawnGun(weapon, (*gun.upgrades, item.name)) if mask[i] else gun)
        left = self.budget - kit.cost
        return KitInput(slots, items, item_slot, mask, np.asarray([self.budget, left], np.float32) / _BUDGET)

    def _vector(self, gun: DrawnGun) -> np.ndarray[Any, Any]:
        if gun not in self._vectors:
            self._vectors[gun] = weapon_stats.vector(self.pool.stats, gun.weapon, gun.upgrades)
        return self._vectors[gun]


def start(pool: Pool, team: str, template: str, budget: int) -> KitChoice:
    """The empty kit of a class with `budget` supply points."""
    if template not in live_classes.slots(pool.classes, team):
        raise kit_draw.KitDrawError(f"{team} has no squad slot for {template}")
    return KitChoice(pool, team, template, budget)


__all__ = [
    "DONE",
    "ITEM_FIELDS",
    "KINDS",
    "LAYOUT",
    "MAX_ROWS",
    "SLOT_FIELDS",
    "Item",
    "KitChoice",
    "KitInput",
    "start",
]
