"""Drops and pickups by the weapon slot, with the slots and weapons of the live theater."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import weapon_slots
from mapgen.sim.guns import stat_row, takes_magazines_of
from mapgen.sim.jaxdrops import (
    FIREARM,
    FREE,
    GRENADE,
    GUN_SLOTS,
    NO_LIMIT,
    CarryRules,
    ItemTables,
    drop_on_death,
    no_items,
    pickup_taking,
)
from mapgen.sim.jaxguns import gun_list, gun_tables, takes_spares

SLOTS = weapon_slots.load()
NAMES = ("weapon_m4a1", "weapon_akm", "weapon_mp5", "weapon_m9", "weapon_toz", "weapon_mk18", "weapon_m249")
RIFLE, AKM, SMG, PISTOL, SHOTGUN, CARBINE, OPEN_BOLT = range(len(NAMES))
GUNS = [stat_row(n) for n in NAMES]
TABLES = gun_tables(GUNS)
HERE = jnp.zeros((1, 3), jnp.float32)
GOLDEN = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"


def _rules(capacity: tuple[int, int] = (1, 1), *, kinds: int = NO_LIMIT, keeps: bool = False) -> CarryRules:
    slots = [GUN_SLOTS.index(weapon_slots.slot_of(SLOTS, n)) for n in NAMES]
    return CarryRules(
        slot=jnp.asarray(slots, jnp.int32),
        fits=TABLES.fits,
        chamber=TABLES.chamber,
        capacity=jnp.asarray([capacity], jnp.int32),
        explosives=jnp.asarray([kinds], jnp.int32),
        keeps=jnp.asarray([keeps]),
    )


def _guns(rows: list[int], hand: int, clips: list[int]) -> dict[str, Any]:
    """One agent with the guns `rows`, the one at place `hand` in its hand and `clips` rounds in each."""
    g = gun_list(TABLES, jnp.asarray([rows + [-1] * (3 - len(rows))]))
    g["list_clip"] = jnp.asarray([clips + [0] * (3 - len(clips))], jnp.int32)
    row = max(rows[hand], 0) if rows else 0
    return {
        **g,
        "hand": jnp.asarray([hand], jnp.int32),
        "kit": jnp.asarray([row], jnp.int32),
        "clip": g["list_clip"][:, hand],
        "mags": g["list_mags"][:, hand],
        "estimate": g["list_clip"][:, hand].astype(jnp.float32),
        "racked": jnp.asarray([True]),
        "uncocked": jnp.zeros(1, bool),
        "burst": jnp.zeros(1, jnp.int32),
        "kind": jnp.zeros(1, jnp.int32),
        "reload": jnp.zeros(1, jnp.float32),
        "wait": jnp.zeros(1, jnp.float32),
        "queue": jnp.asarray([2], jnp.int32),
        "fire_mode": g["list_fire_mode"][:, hand],
        "changing": jnp.asarray([False]),
    }


def _lying(items: ItemTables) -> list[tuple[int, int]]:
    """The guns on the ground, each with its rounds."""
    kind = np.asarray(items.kind) == FIREARM
    return sorted(zip(np.asarray(items.gun)[kind].tolist(), np.asarray(items.rounds)[kind].tolist(), strict=True))


@pytest.mark.parametrize(
    ("rows", "hand", "clips", "left"),
    [
        ([SMG], 0, [30], []),
        ([RIFLE], 0, [0], []),
        ([RIFLE], 0, [1], []),
        ([RIFLE], 0, [2], [(RIFLE, 2)]),
        ([OPEN_BOLT], 0, [1], [(OPEN_BOLT, 1)]),
        ([RIFLE, PISTOL], 1, [12, 15], [(RIFLE, 12)]),
        ([RIFLE, AKM, PISTOL], 0, [5, 6, 7], [(RIFLE, 5), (AKM, 6)]),
    ],
    ids=[
        "secondary in hand",
        "empty primary",
        "a chambered round alone",
        "one round more",
        "no chamber",
        "stowed primary",
        "two primaries",
    ],
)
def test_the_dead_leave_their_loaded_primaries(
    rows: list[int], hand: int, clips: list[int], left: list[tuple[int, int]]
) -> None:
    start = _guns(rows, hand, clips)
    items, g, _ = drop_on_death(no_items(), start, jnp.zeros((1, 2)), HERE, jnp.ones(1, bool), rules=_rules())
    assert _lying(items) == left
    assert int(g["clip"][0]) == 0
    assert int(g["list_clip"].sum()) == 0


def test_a_player_that_dies_in_its_own_spawn_zone_leaves_nothing() -> None:
    items, _, nades = drop_on_death(
        no_items(), _guns([RIFLE], 0, [30]), jnp.asarray([[2, 1]]), HERE, jnp.ones(1, bool), rules=_rules(keeps=True)
    )
    assert not (np.asarray(items.kind) != FREE).any()
    assert int(nades.sum()) == 0


@jax.jit
def _use(items: ItemTables, g: dict[str, Any], nades: Any, rules: CarryRules) -> Any:
    eye = jnp.asarray([[-20.0, 0.0, 2.0]], jnp.float32)
    ahead = jnp.asarray([[1.0, 0.0, 0.0]], jnp.float32)
    on = jnp.ones(1, bool)
    return pickup_taking(items, g, nades, HERE, eyes=eye, views=ahead, alive=on, want=on, draw=TABLES.draw, rules=rules)


def _item(kind: int, *, gun: int = 0, rounds: int = 0, count: int = 0, nade: int = 0) -> ItemTables:
    values = {"kind": kind, "gun": gun, "rounds": rounds, "count": count, "grenade_kind": nade}
    items = no_items()
    return items._replace(**{k: getattr(items, k).at[0].set(v) for k, v in values.items()})


def _after(g: dict[str, Any]) -> dict[int, int]:
    """The guns that the agent carries with their rounds, the one in hand first."""
    hand, rows = int(g["hand"][0]), np.asarray(g["list_kit"])[0].tolist()
    clips = np.asarray(g["list_clip"])[0].tolist()
    clips[hand] = int(g["clip"][0])
    order = [hand, *(i for i in range(len(rows)) if i != hand)]
    return {rows[i]: clips[i] for i in order if rows[i] >= 0}


@pytest.mark.parametrize(
    ("rows", "hand", "capacity", "takes", "carried", "lying"),
    [
        # A pistol in hand and no primary: the rifle has room, and the pistol stays.
        ([PISTOL], 0, (1, 1), AKM, {AKM: 9, PISTOL: 11}, []),
        # The primary slot is full and the pistol is in hand: the put-away rifle drops.
        ([RIFLE, PISTOL], 1, (1, 1), AKM, {AKM: 9, PISTOL: 12}, [(RIFLE, 11)]),
        # The slot is full and its gun is in hand.
        ([RIFLE, PISTOL], 0, (1, 1), AKM, {AKM: 9, PISTOL: 12}, [(RIFLE, 11)]),
        # A secondary goes to the secondary slot, although it is a shotgun.
        ([RIFLE, PISTOL], 0, (1, 1), SHOTGUN, {SHOTGUN: 9, RIFLE: 11}, [(PISTOL, 12)]),
        # Gear with one more primary slot.
        ([RIFLE, PISTOL], 0, (2, 1), AKM, {AKM: 9, RIFLE: 11, PISTOL: 12}, []),
        # Two of three secondaries drop none; the last one of the list makes room when none is in hand.
        ([PISTOL, SMG], 0, (0, 3), SHOTGUN, {SHOTGUN: 9, PISTOL: 11, SMG: 12}, []),
        ([RIFLE, PISTOL, SMG], 0, (1, 2), SHOTGUN, {SHOTGUN: 9, RIFLE: 11, PISTOL: 12}, [(SMG, 13)]),
        # Gear that gives the primary slot no place: the empty slot takes the gun all the same.
        ([PISTOL, SMG], 0, (0, 3), AKM, {AKM: 9, PISTOL: 11, SMG: 12}, []),
        # The slot holds more than its capacity: one gun drops and the pickup still fails.
        ([SMG, PISTOL, RIFLE], 0, (1, 1), SHOTGUN, {PISTOL: 12, RIFLE: 13}, [(SMG, 11), (SHOTGUN, 9)]),
    ],
)
def test_a_gun_goes_into_its_own_slot(  # noqa: PLR0917 - the columns of the table
    rows: list[int],
    hand: int,
    capacity: tuple[int, int],
    takes: int,
    carried: dict[int, int],
    lying: list[tuple[int, int]],
) -> None:
    start = _guns(rows, hand, [11, 12, 13][: len(rows)])
    items, g, _, taken = _use(
        _item(FIREARM, gun=takes, rounds=9), start, jnp.zeros((1, 2), jnp.int32), _rules(capacity)
    )
    assert _after(g) == carried
    assert next(iter(_after(g))) == next(iter(carried))
    assert int(g["kit"][0]) == next(iter(carried))
    assert _lying(items) == lying
    assert int(taken[0]) == (FIREARM if takes in carried else -1)
    # The burst ends with a new gun in hand, and only then.
    assert int(g["queue"][0]) == (2 if next(iter(carried)) == rows[hand] else 0)


def test_the_agents_that_use_take_turns_and_the_others_take_nothing() -> None:
    each = [_guns([RIFLE], 0, [30]), _guns([RIFLE], 0, [11]), _guns([PISTOL], 0, [12])]
    g = {k: jnp.concatenate([one[k] for one in each]) for k in each[0]}
    one = _rules()
    many = {k: jnp.repeat(getattr(one, k), 3, axis=0) for k in ("capacity", "explosives", "keeps")}
    items, g, _, taken = pickup_taking(
        _item(FIREARM, gun=AKM, rounds=9),
        g,
        jnp.zeros((3, 2), jnp.int32),
        jnp.zeros((3, 3), jnp.float32),
        eyes=jnp.tile(jnp.asarray([[-20.0, 0.0, 2.0]], jnp.float32), (3, 1)),
        views=jnp.tile(jnp.asarray([[1.0, 0.0, 0.0]], jnp.float32), (3, 1)),
        alive=jnp.ones(3, bool),
        want=jnp.asarray([False, True, True]),
        draw=TABLES.draw,
        rules=one._replace(**many),
    )
    # The first agent does not use. The second one takes the gun, and the third one the gun that the second one left.
    assert taken.tolist() == [-1, FIREARM, FIREARM]
    held = [_after({k: v[i : i + 1] for k, v in g.items()}) for i in range(3)]
    assert held == [{RIFLE: 30}, {AKM: 9}, {RIFLE: 11, PISTOL: 12}]
    assert _lying(items) == []


def test_magazines_of_another_size_load_into_a_gun_of_the_same_ammunition() -> None:
    guns = [
        stat_row(n)
        for n in ("weapon_mp5", "weapon_sterling", "weapon_m4a1", "weapon_mk18", "weapon_m249", "weapon_m590")
    ]
    mp5, sterling = guns[:2]
    assert (mp5.magazine, sterling.magazine) == (30, 34)
    assert takes_magazines_of(mp5, sterling)
    assert not takes_magazines_of(guns[2], guns[4])
    fits = gun_tables(guns).fits
    for i, one in enumerate(guns):
        for k, other in enumerate(guns):
            assert bool(takes_spares(fits, i, k)) is takes_magazines_of(one, other)


def test_the_magazines_of_the_dropped_gun_stay_only_when_they_load_into_the_new_one() -> None:
    assert [takes_magazines_of(GUNS[g], GUNS[RIFLE]) for g in (AKM, CARBINE)] == [False, True]
    for takes in (RIFLE, AKM, CARBINE):
        g = _use(_item(FIREARM, gun=takes, rounds=9), _guns([RIFLE], 0, [5]), jnp.zeros((1, 2), jnp.int32), _rules())[1]
        assert bool(g["mags"].sum()) is (takes == RIFLE or takes_magazines_of(GUNS[takes], GUNS[RIFLE]))


def test_the_magazines_of_a_gun_given_away_wait_for_a_gun_that_takes_them() -> None:
    none = jnp.zeros((1, 2), jnp.int32)
    start = _guns([RIFLE], 0, [5])
    own = start["mags"].tolist()
    start |= {"pack_kit": jnp.asarray([-1]), "pack_mags": jnp.zeros_like(start["mags"])}
    akm = _use(_item(FIREARM, gun=AKM, rounds=9), start, none, _rules())[1]
    assert int(akm["mags"].sum()) == 0
    assert (akm["pack_kit"].tolist(), akm["pack_mags"].tolist()) == ([RIFLE], own)
    carbine = _use(_item(FIREARM, gun=CARBINE, rounds=9), akm, none, _rules())[1]
    assert carbine["mags"].tolist() == own
    assert int(carbine["pack_mags"].sum()) == 0


def test_a_grenade_that_the_player_has_the_most_of_stays_on_the_ground() -> None:
    guns, rules = _guns([RIFLE], 0, [5]), _rules()._replace(most=jnp.asarray([4, 2]))
    for held, taken_to in (([3, 0], [4, 0]), ([4, 0], [4, 0])):
        items, _, nades, taken = _use(_item(GRENADE, count=1, nade=0), guns, jnp.asarray([held]), rules)
        assert nades.tolist() == [taken_to]
        assert (int(taken[0]) == GRENADE) is (held != taken_to)
        assert bool((np.asarray(items.kind) == GRENADE).any()) is (held == taken_to)


def test_a_grenade_of_a_new_kind_needs_room_in_the_explosive_slot() -> None:
    held = jnp.asarray([[2, 1, 0]], jnp.int32)
    new = _item(GRENADE, count=1, nade=2)
    guns = _guns([RIFLE], 0, [5])
    _, _, nades, taken = _use(new, guns, held, _rules(kinds=3))
    assert nades.tolist() == [[2, 1, 1]]
    assert int(taken[0]) == GRENADE
    # Full: the last kind that it holds makes room.
    items, _, nades, _ = _use(new, guns, held, _rules(kinds=2))
    assert nades.tolist() == [[2, 0, 1]]
    lying = np.asarray(items.kind) == GRENADE
    assert np.asarray(items.grenade_kind)[lying].tolist() == [1]
    # A kind that it holds needs no new place.
    _, _, nades, _ = _use(_item(GRENADE, count=1, nade=1), guns, held, _rules(kinds=2))
    assert nades.tolist() == [[2, 2, 0]]


def test_the_drops_and_the_pickups_are_those_measured_in_the_game() -> None:
    none = jnp.zeros((1, 2), jnp.int32)

    def dead(rows: list[int], hand: int, clips: list[int]) -> list[tuple[int, int]]:
        gone = jnp.ones(1, bool)
        return _lying(drop_on_death(no_items(), _guns(rows, hand, clips), none, HERE, gone, rules=_rules())[0])

    rifle = _item(FIREARM, gun=AKM, rounds=9)
    empty, secondary, stowed = dead([RIFLE], 0, [0]), dead([SMG], 0, [30]), dead([RIFLE, PISTOL], 1, [12, 15])
    swapped = _lying(_use(rifle, _guns([RIFLE, PISTOL], 1, [12, 15]), none, _rules())[0])
    both = _after(_use(rifle, _guns([PISTOL, SMG], 0, [15, 30]), none, _rules((0, 2)))[1])
    assert set(both) == {AKM, PISTOL, SMG}
    played = {
        "kit_drop.death_empty_primary.items": len(empty),
        "kit_drop.death_full_secondary_in_hand.items": len(secondary),
        "kit_drop.death_primary_put_away.items": len(stowed),
        "kit_drop.death_primary_put_away.clip": stowed[0][1],
        "kit_drop.pickup_primary_slot_full.items": len(swapped),
        "kit_drop.pickup_primary_slot_full.clip": swapped[0][1],
        "kit_pickup.two_secondaries_and_sling.primary_taken": int(AKM in both),
    }
    measured = {v["name"]: v for v in json.loads(GOLDEN.read_text())["values"]}
    assert {n for n in measured if n.startswith(("kit_drop.", "kit_pickup."))} == set(played)
    for name, value in played.items():
        assert abs(value - measured[name]["expected"]) <= measured[name]["tolerance"], name
