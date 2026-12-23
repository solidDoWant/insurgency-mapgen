"""The known-item slots of level 1: made from the bot's own sight, remembered, and dropped after `not found`."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.jaxdrops import FIREARM, GRENADE, ItemTables
from mapgen.sim.level1items import CLASS_WIDTH, FIELDS, GRENADE_KINDS, SLOTS
from mapgen.sim.observation_sources import LEVEL1
from tests.sim.items_by_hand import Compiled
from tests.sim.test_level1env import _env, _goto

CAPACITY = 20
CLASS_ROWS = np.asarray([[1.0, 0.0, 0.3], [0.0, 1.0, 0.7]], np.float32)  # two guns of the catalogue
MAGAZINES = np.asarray([30, 20])
HERE = np.zeros((1, 1, 3))


def world(entries: list[dict[str, Any]]) -> ItemTables:
    """One round of world items, one dict per used slot."""
    kind = np.zeros((1, CAPACITY), np.int32)
    pos = np.zeros((1, CAPACITY, 3), np.float32)
    gun = np.zeros((1, CAPACITY), np.int32)
    rounds = np.zeros((1, CAPACITY), np.int32)
    count = np.zeros((1, CAPACITY), np.int32)
    grenade = np.zeros((1, CAPACITY), np.int32)
    for n, e in enumerate(entries):
        kind[0, n] = e["kind"]
        pos[0, n] = e.get("pos", (0.0, 0.0, 0.0))
        gun[0, n] = e.get("gun", 0)
        rounds[0, n] = e.get("rounds", 0)
        count[0, n] = e.get("count", 0)
        grenade[0, n] = e.get("grenade_kind", 0)
    return ItemTables(kind=kind, pos=pos, gun=gun, rounds=rounds, count=count, grenade_kind=grenade)


def memory() -> Compiled:
    return Compiled(1, 1, CLASS_ROWS, MAGAZINES, ("frag", "smoke", "flash"), fill_prior=0.5)


def seen(*items: int) -> np.ndarray[Any, Any]:
    out = np.zeros((1, 1, CAPACITY), bool)
    out[0, 0, list(items)] = True
    return out


def observed(m: Compiled, now: float = 10.0) -> bytes:
    rows = m.rows(HERE, now)
    return b"".join(rows[k].tobytes() for k in sorted(rows))


def test_changing_an_item_the_bot_cannot_see_leaves_the_observation_the_same() -> None:
    base = [
        {"kind": FIREARM, "pos": (100.0, 0.0, 0.0), "gun": 0, "rounds": 30},
        {"kind": GRENADE, "pos": (300.0, 0.0, 0.0), "count": 2, "grenade_kind": 1},
    ]
    changed = [
        base[0],
        {"kind": FIREARM, "pos": (900.0, 50.0, 0.0), "gun": 1, "rounds": 3},
    ]
    a, b = memory(), memory()
    a.see_items(world(base), seen(0), HERE, 1.0)
    b.see_items(world(changed), seen(0), HERE, 1.0)
    assert observed(a) == observed(b)


def test_a_dropped_item_shows_where_the_owner_fell_not_where_it_rests() -> None:
    fell = np.asarray([50.0, 0.0, 0.0])
    a, b = memory(), memory()
    fallen = world([{"kind": FIREARM, "pos": (50.0, 0, 0)}, {"kind": GRENADE}])
    a.see_drop(0, 0, [0, 1], items=fallen, where=fell, now=1.0, here=HERE[0, 0])
    rested = world([{"kind": FIREARM, "pos": (180.0, 40.0, 0), "rounds": 2}, {"kind": GRENADE, "count": 3}])
    b.see_drop(0, 0, [0, 1], items=rested, where=fell, now=1.0, here=HERE[0, 0])
    assert observed(a) == observed(b)


def test_moving_an_item_the_bot_sees_changes_the_observation() -> None:
    m = memory()
    m.see_items(world([{"kind": FIREARM, "pos": (100.0, 0.0, 0.0)}]), seen(0), HERE, 1.0)
    before = m.rows(HERE, 2.0)["item_position"][0, 0, 0].copy()
    m.see_items(world([{"kind": FIREARM, "pos": (228.0, 0.0, 0.0)}]), seen(0), HERE, 2.0)
    after = m.rows(HERE, 2.0)["item_position"][0, 0, 0]
    np.testing.assert_allclose(before, [100.0 / 128, 0, 0])
    np.testing.assert_allclose(after, [228.0 / 128, 0, 0])


def test_a_seen_rifle_shows_no_grenade_kind() -> None:
    m = memory()
    m.see_items(world([{"kind": FIREARM, "pos": (10.0, 0, 0), "gun": 1}]), seen(0), HERE, 1.0)
    rows = m.rows(HERE, 1.0)
    assert rows["item_kind"][0, 0, 0].tolist() == [1.0, 0.0]
    assert rows["item_grenade_kind"][0, 0, 0].tolist() == [0.0] * len(GRENADE_KINDS)
    assert rows["item_class"][0, 0, 0].tolist() == CLASS_ROWS[1].tolist()


def test_a_seen_grenade_shows_its_kind_and_a_count_of_one() -> None:
    m = memory()
    m.see_items(world([{"kind": GRENADE, "pos": (10.0, 0, 0), "count": 3, "grenade_kind": 2}]), seen(0), HERE, 1.0)
    rows = m.rows(HERE, 1.0)
    assert rows["item_grenade_kind"][0, 0, 0].tolist() == [float(k == "flash") for k in GRENADE_KINDS]
    assert rows["item_count"][0, 0, 0] == 1.0


def test_the_own_drop_is_exact_and_another_drop_is_the_prior_less_rounds_seen_fired() -> None:
    items = world([{"kind": FIREARM, "gun": 1, "rounds": 5}, {"kind": GRENADE, "count": 3}])
    own, other = memory(), memory()
    own.see_drop(0, 0, [0, 1], items=items, where=np.zeros(3), now=1.0, here=HERE[0, 0], own=True)
    other.see_drop(0, 0, [0, 1], items=items, where=np.zeros(3), now=1.0, here=HERE[0, 0], rounds_seen_fired=4)
    a, b = own.rows(HERE, 1.0), other.rows(HERE, 1.0)
    firearm = int(np.argmax(a["item_kind"][0, 0, :, 0]))
    grenade = 1 - firearm
    assert a["item_fill"][0, 0, firearm] == np.float32(5 / 20)
    assert a["item_count"][0, 0, grenade] == 3.0
    firearm_b = int(np.argmax(b["item_kind"][0, 0, :, 0]))
    assert b["item_fill"][0, 0, firearm_b] == np.float32(0.5 - 4 / 20)
    assert b["item_count"][0, 0, 1 - firearm_b] == 1.0


def test_slots_hold_the_newest_four_newest_first() -> None:
    m = memory()
    entries = [{"kind": FIREARM, "pos": (10.0 * (n + 1), 0, 0)} for n in range(SLOTS + 1)]
    for n in range(SLOTS + 1):
        m.see_items(world(entries), seen(n), HERE, float(n))
    rows = m.rows(HERE, 10.0)
    assert rows["item_known"].sum() == SLOTS
    assert rows["item_seen_ago"][0, 0].tolist() == [6.0, 7.0, 8.0, 9.0]


def test_not_found_marks_the_slot_and_a_sighting_before_the_decision_keeps_it() -> None:
    items = world([{"kind": FIREARM, "pos": (100.0, 0, 0)}])
    m = memory()
    m.see_items(items, seen(0), HERE, 1.0)
    m.decide()
    m.mark_not_found(0, 0, m.ordered_item(0, 0, 0))
    assert m.rows(HERE, 2.0)["item_not_found"][0, 0, 0] == 1.0
    m.see_items(world([{"kind": FIREARM, "pos": (140.0, 0, 0)}]), seen(0), HERE, 3.0)
    m.decide()
    rows = m.rows(HERE, 3.0)
    assert rows["item_known"][0, 0, 0] == 1.0
    assert rows["item_not_found"][0, 0, 0] == 0.0
    np.testing.assert_allclose(rows["item_position"][0, 0, 0], [140.0 / 128, 0, 0])


def test_after_not_found_with_no_new_sighting_the_slot_is_gone_and_the_pickup_mask_has_no_slot_there() -> None:
    items = world([{"kind": FIREARM, "pos": (100.0, 0, 0)}, {"kind": GRENADE, "pos": (-200.0, 0, 0)}])
    m = memory()
    m.see_items(items, seen(0), HERE, 1.0)
    m.see_items(items, seen(1), HERE, 2.0)
    empty_spot = np.argmax(m.rows(HERE, 2.0)["item_kind"][0, 0, :, 0])
    m.decide()
    m.mark_not_found(0, 0, m.ordered_item(0, 0, int(empty_spot)))
    m.decide()
    rows = m.rows(HERE, 3.0)
    assert m.pickup_mask()[0, 0].tolist() == [True, False, False, False]
    assert rows["item_kind"][0, 0, 0].tolist() == [0.0, 1.0]
    np.testing.assert_allclose(rows["item_position"][0, 0, 0], [-200.0 / 128, 0, 0])


def test_with_the_contract_the_observation_holds_the_item_slots_empty_and_without_it_none() -> None:
    off = _env(1, area_rows=6).observation()
    on = _env(1, contract=True, area_rows=6).observation()
    rounds, learners = np.asarray(on.alive).shape
    widths = {
        "item_position": (3,),
        "item_kind": (2,),
        "item_class": (CLASS_WIDTH,),
        "item_grenade_kind": (len(GRENADE_KINDS),),
    }
    for name in FIELDS:
        assert getattr(off, name) is None, name
        value = np.asarray(getattr(on, name))
        assert value.shape == (rounds, learners, SLOTS, *widths.get(name, ())), name
        assert not value.any(), name
    assert set(FIELDS) <= set(LEVEL1)


def test_a_decision_in_the_environment_removes_a_slot_marked_not_found() -> None:
    env = _env(1, contract=True, area_rows=6)
    known = Compiled(env=env)
    rounds, learners = np.asarray(env.observation().alive).shape
    items = world([{"kind": GRENADE, "pos": (5.0, 0, 0)}])
    items = items._replace(**{k: np.repeat(np.asarray(v), rounds, axis=0) for k, v in items._asdict().items()})
    visible = np.zeros((rounds, learners, CAPACITY), bool)
    visible[:, :, 0] = True
    known.see_items(items, visible, np.zeros((rounds, learners, 3)), env.time)
    assert np.asarray(env.observation().item_known)[:, :, 0].all()
    target = max(a.id for a in env.sim_map.areas)
    env.set_action(_goto(env, target))
    known.mark_not_found(0, 0, known.ordered_item(0, 0, 0))
    env.set_action(_goto(env, target))
    after = np.asarray(env.observation().item_known)
    assert after[0, 0, 0] == 0.0
    assert after.sum() == rounds * learners - 1


def test_an_item_that_moves_out_of_sight_keeps_its_remembered_place_until_seen_again() -> None:
    m = memory()
    m.see_items(world([{"kind": FIREARM, "pos": (100.0, 0, 0)}]), seen(0), HERE, 1.0)
    moved = world([{"kind": FIREARM, "pos": (400.0, 0, 0)}])
    m.see_items(moved, seen(), HERE, 5.0)
    rows = m.rows(HERE, 5.0)
    np.testing.assert_allclose(rows["item_position"][0, 0, 0], [100.0 / 128, 0, 0])
    assert rows["item_seen_ago"][0, 0, 0] == 4.0
    assert m.rows(HERE, 7.0)["item_seen_ago"][0, 0, 0] == 6.0
    m.see_items(moved, seen(0), HERE, 7.0)
    rows = m.rows(HERE, 7.0)
    np.testing.assert_allclose(rows["item_position"][0, 0, 0], [400.0 / 128, 0, 0])
    assert rows["item_seen_ago"][0, 0, 0] == 0.0


def test_not_found_goes_to_the_ordered_item_after_a_new_sighting_reorders_the_slots() -> None:
    items = world(
        [
            {"kind": FIREARM, "pos": (100.0, 0, 0)},
            {"kind": FIREARM, "pos": (200.0, 0, 0)},
            {"kind": FIREARM, "pos": (300.0, 0, 0)},
        ]
    )
    m = memory()
    m.see_items(items, seen(0), HERE, 1.0)
    m.see_items(items, seen(1), HERE, 2.0)
    m.decide()
    ordered = m.ordered_item(0, 0, 1)
    np.testing.assert_allclose(m.rows(HERE, 2.0)["item_position"][0, 0, 1], [100.0 / 128, 0, 0])
    m.see_items(items, seen(2), HERE, 3.0)
    m.mark_not_found(0, 0, ordered)
    m.decide()
    left = m.rows(HERE, 3.0)["item_position"][0, 0, :2, 0] * 128
    np.testing.assert_allclose(left, [300.0, 200.0])
    assert m.pickup_mask()[0, 0].tolist() == [True, True, False, False]


def test_a_world_index_seen_far_from_its_remembered_place_starts_a_fresh_belief() -> None:
    m = memory()
    own = world([{"kind": FIREARM, "pos": (0.0, 0, 0), "gun": 1, "rounds": 5}])
    m.see_drop(0, 0, [0], items=own, where=np.zeros(3), now=1.0, here=HERE[0, 0], own=True)
    m.see_items(world([{"kind": FIREARM, "pos": (30.0, 0, 0), "gun": 1}]), seen(0), HERE, 2.0)
    assert m.rows(HERE, 2.0)["item_fill"][0, 0, 0] == np.float32(5 / 20)
    m.see_items(world([{"kind": FIREARM, "pos": (500.0, 0, 0), "gun": 1}]), seen(0), HERE, 3.0)
    assert m.rows(HERE, 3.0)["item_fill"][0, 0, 0] == np.float32(0.5)


def test_a_not_found_for_an_item_whose_world_index_was_reused_leaves_the_new_item() -> None:
    m = memory()
    m.see_items(world([{"kind": FIREARM, "pos": (100.0, 0, 0)}]), seen(0), HERE, 1.0)
    m.decide()
    ordered = m.ordered_item(0, 0, 0)
    m.see_items(world([{"kind": GRENADE, "pos": (900.0, 0, 0)}]), seen(0), HERE, 2.0)
    m.mark_not_found(0, 0, ordered)
    m.decide()
    rows = m.rows(HERE, 3.0)
    assert m.pickup_mask()[0, 0].tolist() == [True, False, False, False]
    assert rows["item_not_found"][0, 0, 0] == 0.0
    np.testing.assert_allclose(rows["item_position"][0, 0, 0], [900.0 / 128, 0, 0])


def test_the_kept_slots_are_those_of_a_sort_after_every_sighting() -> None:
    """More items in sight than slots, some moved, over many ticks: the memory holds what adding the items one by one,
    each followed by a full sort and a cut to `SLOTS`, leaves."""
    rng = np.random.default_rng(5)
    m = memory()
    expected: list[dict[str, Any]] = []
    here = np.asarray(HERE[0, 0], np.float64)
    spots = np.round(rng.uniform(-300, 300, (9, 3)))
    for tick in range(60):
        now = float(tick)
        spots[rng.integers(9)] += rng.choice([0.0, 1.0, 500.0]) * rng.choice([-1.0, 1.0])
        kinds = rng.choice([FIREARM, GRENADE], 9)
        entries = [{"kind": int(k), "pos": tuple(p)} for k, p in zip(kinds, spots.tolist(), strict=True)]
        shown = np.flatnonzero(rng.random(9) < 0.6)
        m.see_items(world(entries), seen(*shown.tolist()), HERE, now)
        for n in shown.tolist():
            old = next((s for s in expected if s["item"] == n), None)
            fresh = {"item": n, "at": tuple(spots[n].tolist()), "seen": now, "kind": int(kinds[n])}
            if old is None:
                expected.append(fresh)
            else:
                old.update(fresh)
            expected.sort(key=lambda s: (-s["seen"], float(np.linalg.norm(np.array(s["at"]) - here)), s["item"]))
            del expected[SLOTS:]
        got = [{"item": s.item, "at": tuple(s.position), "seen": s.seen_at, "kind": s.kind} for s in m.slots[0][0]]
        assert got == expected
