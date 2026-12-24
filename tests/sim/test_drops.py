"""Dropped weapons and grenades as world items: drops on death and pickups within the measured range."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.features import Features
from mapgen.sim.guns import SEMI, Gun
from mapgen.sim.intent import Intent
from mapgen.sim.jaxdrops import (
    FIREARM,
    FREE,
    GRENADE,
    ITEM_LIMIT,
    ITEM_SECONDS,
    MIN_ITEM_LIMIT,
    PICKUP_RANGE,
    PICKUP_SECONDS,
    could_see,
    drop_on_death,
    no_items,
    pickup_tick,
)
from mapgen.sim.jaxguns import gun_state, gun_tables

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, draw=0.7)
OTHER = Gun(cycle=0.1, magazine=100, spares=2, chamber=False, tactical=3.0, empty=4.0, draw=0.9)
# The draw time of each gun of the catalogue: RIFLE is row 0, OTHER row 1.
DRAWS = jnp.asarray([0.7, 0.9], jnp.float32)


def _world(positions: list[tuple[float, float, float]], guns: list[Gun]) -> Any:
    tables = gun_tables(guns)
    g = {k: jnp.asarray(v[0]) for k, v in gun_state(guns, tables, 1).items()}
    return jnp.asarray(positions, jnp.float32), g


def _aim(pos: Any, at: Any = (0.0, 0.0, 0.0)) -> dict[str, Any]:
    """Eyes 64 above the feet, and every agent looking at `at` (the item lies at the death position)."""
    eyes = pos + jnp.asarray([0.0, 0.0, 64.0])
    d = jnp.asarray(at, jnp.float32)[None, :] - eyes
    return {"eyes": eyes, "views": d / jnp.linalg.norm(d, axis=1, keepdims=True)}


def _drop_one(clip: int = 17) -> tuple[Any, Any]:
    """Agent 0 dies holding RIFLE with `clip` rounds; agent 1 lives (RIFLE too)."""
    pos, g = _world([(0, 0, 0), (500, 0, 0)], [RIFLE, RIFLE])
    g["clip"] = g["clip"].at[0].set(clip)
    items, g, nades = drop_on_death(no_items(), g, jnp.asarray([2, 0]), pos, jnp.asarray([True, False]))
    return items, nades


def _picker(distance: float, guns: list[Gun], mags: Any = None) -> tuple[Any, Any, Any, Any]:
    """Agent 0 died at the origin with 17 rounds in RIFLE; agent 1 stands `distance` away and presses use."""
    pos, g = _world([(0, 0, 0), (distance, 0, 0)], guns)
    # One catalogue row per distinct weapon: equal guns are the same weapon.
    g["kit"] = jnp.asarray([0, 0 if guns[0] is guns[1] else 1], jnp.int32)
    g["clip"] = g["clip"].at[0].set(17)
    if mags is not None:
        g["mags"] = jnp.asarray(mags)
    items, g, nades = drop_on_death(no_items(), g, jnp.asarray([0, 0]), pos, jnp.asarray([True, False]))
    return items, g, nades, pos


def test_a_death_drops_the_held_gun_with_its_loaded_clip_and_the_grenades() -> None:
    items, nades = _drop_one()
    kinds = list(np.asarray(items.kind))
    assert kinds.count(FIREARM) == 1
    assert kinds.count(GRENADE) == 1
    gun_slot = kinds.index(FIREARM)
    assert int(items.rounds[gun_slot]) == 17
    assert int(items.count[kinds.index(GRENADE)]) == 1
    assert list(np.asarray(nades)) == [0, 0]


def test_a_pickup_at_the_measured_range_takes_the_gun_with_only_its_loaded_clip() -> None:
    items, g, nades, pos = _picker(PICKUP_RANGE, [RIFLE, RIFLE])
    g["mags"] = g["mags"].at[1].set(0)
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    assert int(g["clip"][1]) == 17
    assert int(g["mags"][1].sum()) == 0
    assert float(g["wait"][1]) == pytest.approx(PICKUP_SECONDS + 0.7)


def test_the_held_gun_drops_in_exchange_for_the_picked_up_one() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, OTHER])
    g["clip"] = g["clip"].at[1].set(60)
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    kinds = np.asarray(items.kind)
    slot = int(np.argmax(kinds == FIREARM))
    assert int(g["kit"][1]) == 0
    assert int(items.gun[slot]) == 1
    assert int(items.rounds[slot]) == 60
    # The wait is the draw of the new gun, not of the one put down.
    assert float(g["wait"][1]) == pytest.approx(PICKUP_SECONDS + 0.7)


def test_out_of_range_nothing_is_picked_up() -> None:
    items, g, nades, pos = _picker(96.0, [RIFLE, RIFLE])
    before = int(g["clip"][1])
    items2, g2, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    assert int(g2["clip"][1]) == before
    assert (np.asarray(items2.kind) == np.asarray(items.kind)).all()


def test_without_the_pickup_intent_nothing_is_picked_up() -> None:
    items, g, nades, pos = _picker(5.0, [RIFLE, RIFLE])
    items2, _, _ = pickup_tick(
        items,
        g,
        nades,
        pos,
        **_aim(pos),
        alive=jnp.asarray([False, True]),
        want=jnp.asarray([False, False]),
        draw=DRAWS,
    )
    assert (np.asarray(items2.kind) == np.asarray(items.kind)).all()


def test_carried_magazines_of_the_same_weapon_still_load() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, RIFLE])
    carried = np.asarray(g["mags"][1]).copy()
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    assert (np.asarray(g["mags"][1]) == carried).all()
    assert carried.sum() > 0


def test_carried_magazines_of_another_weapon_do_not_load() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, OTHER])
    assert int(g["mags"][1].sum()) > 0
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    assert int(g["mags"][1].sum()) == 0


def test_a_grenade_pickup_adds_one_grenade_and_keeps_the_gun() -> None:
    pos, g = _world([(0, 0, 0), (20, 0, 0)], [RIFLE, RIFLE])
    items, g, nades = drop_on_death(no_items(), g, jnp.asarray([2, 1]), pos, jnp.asarray([True, False]))
    items = items._replace(kind=jnp.where(items.kind == FIREARM, 0, items.kind))
    clip = int(g["clip"][1])
    items, g, nades = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    assert int(nades[1]) == 2
    assert float(g["wait"][1]) == 0.0
    assert int(g["clip"][1]) == clip
    assert int(g["kit"][1]) == 1
    # The dead agent held two; one of them dropped, and it is taken.
    assert not (np.asarray(items.kind) == GRENADE).any()


def test_twenty_dropped_items_all_stay_and_the_world_has_room_for_twenty_to_fifty() -> None:
    items = no_items()
    pos, g = _world([(0, 0, 0)], [RIFLE])
    for _ in range(MIN_ITEM_LIMIT):
        items, _, _ = drop_on_death(items, g, jnp.asarray([0]), pos, jnp.asarray([True]))
    assert int((np.asarray(items.kind) == FIREARM).sum()) == MIN_ITEM_LIMIT
    with pytest.raises(ValueError, match="at least 20"):
        no_items(MIN_ITEM_LIMIT - 1)
    with pytest.raises(ValueError, match="at most 50"):
        no_items(ITEM_LIMIT + 1)


def test_in_a_full_world_the_items_that_lie_longest_make_room() -> None:
    pos, g = _world([(9, 0, 0), (500, 0, 0)], [RIFLE, RIFLE])
    full = no_items()
    full = full._replace(kind=jnp.full(ITEM_LIMIT, FIREARM, jnp.int32), gun=jnp.full(ITEM_LIMIT, 7, jnp.int32))
    age = jnp.arange(ITEM_LIMIT, dtype=jnp.int32).at[4].set(900)
    # A gun and one grenade: two items go, number 4 and the last one.
    items, _, _ = drop_on_death(full, g, jnp.asarray([3, 0]), pos, jnp.asarray([True, False]), age=age)
    new = np.flatnonzero(np.asarray(items.pos)[:, 0] == 9.0)
    assert new.tolist() == [4, ITEM_LIMIT - 1]
    assert (np.asarray(items.kind) != FREE).all()
    # Without the ages the drops are lost.
    items, _, _ = drop_on_death(full, g, jnp.asarray([3, 0]), pos, jnp.asarray([True, False]))
    assert not (np.asarray(items.pos)[:, 0] == 9.0).any()


def test_who_could_see_an_item_is_the_union_of_the_nav_and_the_rays_both_ways() -> None:
    nav, rays = np.zeros((2, 3, 3), np.uint8)
    nav[0, 1] = rays[2, 1] = 1
    seen = could_see(np.packbits(nav, axis=1), np.packbits(rays, axis=1))
    assert seen.tolist() == [[True, True, False], [True, True, True], [False, True, True]]


def test_drops_are_off_by_default_and_the_default_run_keeps_its_bytes() -> None:
    assert Features().drops is False
    assert "pickup" not in Intent().to_dict()
    # The switch is read by the engagement hook, so it never changes the scenario that is played.
    sentinel: Any = object()
    assert Features(drops=True).apply(sentinel) is sentinel


def test_the_pickup_intent_round_trips() -> None:
    intent = Intent(pickup=True)
    assert Intent.from_dict(intent.to_dict()).pickup is True
    assert dumps(Intent().to_dict()) == dumps(Intent.from_dict(Intent().to_dict()).to_dict())


# The measurement puppet's standing eye over the floor, and where the item's middle lies over its origin: the
# eye is 67 above the middle, as measured (a base pitch of -64.4 degrees at 32 units).
ENGINE_EYE = 69.0
ITEM_MIDDLE = 2.0

# Measured on the map of the measurement: (distance in units, yaw offset, pitch offset in degrees, picked up).
# The offsets turn the view away from the item's middle; a negative pitch looks lower, and the view stops at
# 89 degrees down. Only the numbers of the measurement are here.
AIM_CELLS = [
    *[(32.0, 0.0, p, True) for p in (-90, -45, -30, -20, -15, -10, -5, -2, 0, 2, 5, 10, 15, 20)],
    *[(32.0, 0.0, p, False) for p in (30, 45, 90)],
    *[(32.0, y, 0.0, True) for y in (2, 5, 10, 15, 20, 30, 45, 90)],
    *[(64.0, 0.0, p, True) for p in (-5, -2, 0, 2, 5)],
    *[(64.0, 0.0, p, False) for p in (-90, -45, -30, -20, -15, -10, 10, 15, 20, 30, 45, 90)],
    *[(64.0, y, 0.0, True) for y in (2,)],
    *[(64.0, y, 0.0, False) for y in (5, 10, 15, 20, 30, 45, 90)],
    # The view aimed at the item's edge, and one unit past it.
    (32.0, 6.6, 0.0, True),
    (64.0, 3.39, 0.0, True),
    (32.0, 8.38, 0.0, True),
    (64.0, 4.29, 0.0, True),
]


def _view(distance: float, yaw: float, pitch: float) -> Any:
    """The unit view of a puppet `distance` west of the item, turned off the item's middle by `yaw` and `pitch`."""
    base = np.degrees(np.arctan2(-(ENGINE_EYE - ITEM_MIDDLE), distance))
    down = np.radians(float(np.clip(base + pitch, -89.0, 89.0)))
    turn = np.radians(yaw)
    return jnp.asarray([np.cos(down) * np.cos(turn), np.cos(down) * np.sin(turn), np.sin(down)], jnp.float32)


def _picks_up(distance: float, view: Any, blocked: bool = False) -> bool:
    """Whether agent 1, `distance` west of a gun dropped at the origin, picks it up when it looks along `view`."""
    items, g, nades, _ = _picker(distance, [RIFLE, RIFLE])
    pos = jnp.asarray([(0.0, 0.0, 0.0), (-distance, 0.0, 0.0)], jnp.float32)
    eyes = pos + jnp.asarray([0.0, 0.0, ENGINE_EYE])
    items2, _, _ = pickup_tick(
        items,
        g,
        nades,
        pos,
        eyes=eyes,
        views=jnp.stack([view, view]),
        alive=jnp.asarray([False, True]),
        want=jnp.asarray([False, True]),
        draw=DRAWS,
        blocked=jnp.ones((2, items.kind.shape[0]), bool) if blocked else None,
    )
    return bool(
        (np.asarray(items2.kind) != np.asarray(items.kind)).any()
        or (np.asarray(items2.pos) != np.asarray(items.pos)).any()
    )


@pytest.mark.parametrize(("distance", "yaw", "pitch", "picked"), AIM_CELLS)
def test_the_pickup_matches_every_measured_aim_cell(distance: float, yaw: float, pitch: float, picked: bool) -> None:
    assert _picks_up(distance, _view(distance, yaw, pitch)) is picked


def test_an_item_behind_the_agent_is_not_picked_up() -> None:
    view = _view(40.0, 0.0, 0.0) * jnp.asarray([-1.0, 1.0, 1.0])
    assert not _picks_up(40.0, view)


def test_a_wall_between_the_eye_and_the_item_stops_the_pickup() -> None:
    view = _view(32.0, 0.0, 0.0)
    assert _picks_up(32.0, view)
    assert not _picks_up(32.0, view, blocked=True)


def test_a_use_at_the_measured_miss_distance_picks_up_nothing_even_aimed() -> None:
    assert _picks_up(64.0, _view(64.0, 0.0, 0.0))
    assert not _picks_up(96.0, _view(96.0, 0.0, 0.0))


def _two_items_on_one_line(first: Any, second: Any, look_at: Any) -> Any:
    """Items at `first` and `second` (grenades, one each); agent 1 stands west and looks at `look_at`. Returns the
    grenades agent 1 holds of the item at `first` (0 or 1), and of the item at `second`."""
    pos, g = _world([(0, 0, 0), (-40.0, 0.0, 0.0)], [RIFLE, RIFLE])
    items = no_items()
    slots = jnp.arange(items.kind.shape[0])

    def at(i: int, v: Any) -> Any:
        return jnp.where((slots == i)[:, None], jnp.asarray(v, jnp.float32)[None, :], 0.0)

    items = items._replace(
        kind=jnp.where(slots < 2, GRENADE, FREE),
        pos=at(0, first) + at(1, second),
        count=jnp.where(slots < 2, 1, 0),
    )
    # A low eye (a prone player), so that one level line crosses both boxes.
    eye = jnp.asarray([-40.0, 0.0, ITEM_MIDDLE], jnp.float32)
    d = jnp.asarray(look_at, jnp.float32) - eye
    view = d / jnp.linalg.norm(d)
    items2, _, _ = pickup_tick(
        items,
        g,
        jnp.asarray([0, 0]),
        pos,
        eyes=jnp.stack([eye, eye]),
        views=jnp.stack([view, view]),
        alive=jnp.asarray([False, True]),
        want=jnp.asarray([False, True]),
        draw=DRAWS,
    )
    return int(items2.kind[0]) == FREE, int(items2.kind[1]) == FREE


def test_the_nearer_of_two_items_on_the_view_line_is_taken() -> None:
    far, near = (0.0, 0.0, 0.0), (-20.0, 0.0, 0.0)
    far_taken, near_taken = _two_items_on_one_line(far, near, (-20.0, 0.0, ITEM_MIDDLE))
    assert (far_taken, near_taken) == (False, True)
    # Looking at the farther one along a line that crosses only that box takes it, not the nearer one.
    far_taken, near_taken = _two_items_on_one_line(far, (-20.0, 30.0, 0.0), far)
    assert (far_taken, near_taken) == (True, False)


def test_items_on_the_same_line_at_equal_distance_go_by_slot() -> None:
    same = (-10.0, 0.0, 0.0)
    assert _two_items_on_one_line(same, same, same) == (True, False)


def test_the_life_and_the_number_of_the_items_and_the_grenades_of_a_death_are_the_games() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    reads = {r["name"]: r["expected"] for r in golden["static_reads"]}
    assert reads["item.seconds_until_removed_unseen"] == ITEM_SECONDS
    assert reads["item.most_in_the_world"] == ITEM_LIMIT == no_items().kind.shape[0]
    items, _ = _drop_one()
    assert int(items.count.sum()) == reads["item.grenades_of_a_kind_left_by_a_death"]


def test_a_dying_agent_drops_one_item_per_grenade_kind_held_with_its_kind() -> None:
    pos, g = _world([(0, 0, 0), (500, 0, 0)], [RIFLE, RIFLE])
    held = jnp.asarray([[2, 0, 3], [1, 1, 1]])
    items, _, left = drop_on_death(no_items(), g, held, pos, jnp.asarray([True, False]))
    nade = np.asarray(items.kind) == GRENADE
    assert sorted(
        zip(np.asarray(items.grenade_kind)[nade].tolist(), np.asarray(items.count)[nade].tolist(), strict=True)
    ) == [
        (0, 1),
        (2, 1),
    ]
    assert np.asarray(left).tolist() == [[0, 0, 0], [1, 1, 1]]


def test_a_grenade_pickup_adds_one_grenade_of_the_items_kind() -> None:
    pos, g = _world([(0, 0, 0), (20, 0, 0)], [RIFLE, RIFLE])
    items, g, nades = drop_on_death(no_items(), g, jnp.asarray([[0, 0, 4], [0, 0, 0]]), pos, jnp.asarray([True, False]))
    items = items._replace(kind=jnp.where(items.kind == FIREARM, 0, items.kind))
    _, _, nades = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    assert np.asarray(nades).tolist() == [[0, 0, 0], [0, 0, 1]]


def test_a_gun_keeps_its_fire_mode_where_it_lies() -> None:
    items, g, nades, pos = _picker(50.0, [RIFLE, OTHER])
    lying = int(np.flatnonzero(np.asarray(items.kind) == FIREARM)[0])
    # The dropper's rifle was never set to another mode than the one it starts in; the picker takes it in that mode.
    assert int(items.mode[lying]) == int(g["fire_mode"][0])
    items = items._replace(mode=items.mode.at[lying].set(SEMI))
    _, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]), draw=DRAWS
    )
    assert int(g["fire_mode"][1]) == SEMI
