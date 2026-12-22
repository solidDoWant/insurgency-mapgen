"""The input of the model that chooses a kit: slots from the theater, gear first, and only legal choices."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from mapgen.build.theater import WEAPON_SLOTS
from mapgen.sim import kit_draw, live_classes
from mapgen.sim.kit_draw import Pool
from mapgen.sim.kit_head import DONE, ITEM_FIELDS, KitChoice, start

TEAM = kit_draw.TEAMS[0]
PRIMARY, SECONDARY = WEAPON_SLOTS.index("primary"), WEAPON_SLOTS.index("secondary")


@pytest.fixture(scope="module")
def pool() -> Pool:
    return Pool.live()


def _start(pool: Pool, budget: int) -> KitChoice:
    return start(pool, TEAM, live_classes.slots(pool.classes, TEAM)[0], budget)


def _row(choice: KitChoice, name: str) -> int:
    return [item.name for item in choice.items].index(name)


def _guns_that_fit(choice: KitChoice, slot: int) -> list[str]:
    x = choice.input()
    return [i.name for k, i in enumerate(choice.items) if i.kind == "gun" and x.mask[k] and x.item_slot[k] == slot]


def test_the_gear_that_changes_slots_comes_first(pool: Pool) -> None:
    choice = _start(pool, 120)
    first = choice.input().mask
    offered = [i.name for k, i in enumerate(choice.items) if first[k]]
    assert offered[0] == "done"
    assert all(any(pool.slots["gear"][name]["weapon_slots"].values()) for name in offered[1:])
    later = choice.take(DONE)
    assert not later.finished
    assert not later.input().mask[_row(later, "primary_sling")]


def test_a_kit_with_no_primary_slot_offers_no_gun_for_it(pool: Pool) -> None:
    choice = _start(pool, 120)
    choice = choice.take(_row(choice, "secondary2_sling")).take(DONE)
    assert _guns_that_fit(choice, PRIMARY) == []
    for _ in range(3):
        name = _guns_that_fit(choice, SECONDARY)[0]
        choice = choice.take(_row(choice, name))
    assert _guns_that_fit(choice, SECONDARY) == []
    assert kit_draw.problems(pool, choice.kit(), 120) == []


def test_a_kit_with_two_primary_places_takes_two(pool: Pool) -> None:
    choice = _start(pool, 120)
    choice = choice.take(_row(choice, "primary_sling")).take(DONE)
    for _ in range(2):
        choice = choice.take(_row(choice, _guns_that_fit(choice, PRIMARY)[0]))
    assert _guns_that_fit(choice, PRIMARY) == []
    assert len(choice.kit().guns) == 2
    assert kit_draw.problems(pool, choice.kit(), 120) == []


def test_the_budget_is_an_input_and_masks_what_costs_more(pool: Pool) -> None:
    low, high = _start(pool, 2).take(DONE), _start(pool, 120).take(DONE)
    a, b = low.input(), high.input()
    assert (a.items == b.items).all()
    assert a.budget.tolist() != b.budget.tolist()
    cost = a.items[:, ITEM_FIELDS.index("cost")] * kit_draw.BUDGET_RANGE[1]
    assert not a.mask[cost > 2.01].any()
    assert b.mask[cost > 2.01].any()
    # Buying takes points from what is left, not from the round's budget.
    row = int(np.flatnonzero(b.mask & (cost > 2.01))[0])
    after = high.take(row).input().budget
    assert after[0] == b.budget[0]
    assert after[1] < b.budget[1]


def test_every_legal_sequence_ends_in_a_legal_kit_and_an_illegal_row_is_refused(pool: Pool) -> None:
    rng = np.random.default_rng(1)
    choice = _start(pool, 35)
    while not choice.finished:
        mask = choice.input().mask
        with pytest.raises(kit_draw.KitDrawError, match="no legal choice"):
            choice.take(int(np.flatnonzero(~mask)[0]))
        choice = choice.take(int(rng.choice(np.flatnonzero(mask))))
    assert not choice.input().mask.any()
    assert kit_draw.problems(pool, choice.kit(), 35) == []


def test_a_theater_that_swaps_two_slots_moves_only_the_pointers(pool: Pool) -> None:
    slots = copy.deepcopy(dict(pool.slots))
    swap = {"primary": "secondary", "secondary": "primary"}
    for row in slots["weapons"].values():
        row["slot"] = swap.get(row["slot"], row["slot"])
    before, after = _start(pool, 120).take(DONE), _start(replace(pool, slots=slots), 120).take(DONE)
    a, b = before.input(), after.input()
    assert [i.name for i in before.items] == [i.name for i in after.items]
    assert (a.items == b.items).all()
    guns = [k for k, i in enumerate(before.items) if i.kind == "gun"]
    assert set(a.item_slot[guns]) == {PRIMARY, SECONDARY}
    assert (a.item_slot[guns] + b.item_slot[guns] == PRIMARY + SECONDARY).all()
