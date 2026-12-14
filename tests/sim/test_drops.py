"""Dropped weapons and grenades as world items: drops on death and pickups within the measured range."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.features import Features
from mapgen.sim.guns import Gun
from mapgen.sim.intent import Intent
from mapgen.sim.jaxdrops import (
    FIREARM,
    FREE,
    GRENADE,
    MIN_ITEM_LIMIT,
    PICKUP_CONE_DEGREES,
    PICKUP_RANGE,
    PICKUP_SECONDS,
    drop_on_death,
    no_items,
    pickup_tick,
)
from mapgen.sim.jaxguns import gun_state, gun_tables

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0)
OTHER = Gun(cycle=0.1, magazine=100, spares=2, chamber=False, tactical=3.0, empty=4.0)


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
    assert int(items.count[kinds.index(GRENADE)]) == 2
    assert list(np.asarray(nades)) == [0, 0]


def test_a_pickup_at_the_measured_range_takes_the_gun_with_only_its_loaded_clip() -> None:
    items, g, nades, pos = _picker(PICKUP_RANGE, [RIFLE, RIFLE])
    g["mags"] = g["mags"].at[1].set(0)
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    assert int(g["clip"][1]) == 17
    assert int(g["mags"][1].sum()) == 0
    assert float(g["wait"][1]) == pytest.approx(PICKUP_SECONDS)


def test_the_held_gun_drops_in_exchange_for_the_picked_up_one() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, OTHER])
    g["clip"] = g["clip"].at[1].set(60)
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    kinds = np.asarray(items.kind)
    slot = int(np.argmax(kinds == FIREARM))
    assert int(g["kit"][1]) == 0
    assert int(items.gun[slot]) == 1
    assert int(items.rounds[slot]) == 60


def test_out_of_range_nothing_is_picked_up() -> None:
    items, g, nades, pos = _picker(PICKUP_RANGE + 0.5, [RIFLE, RIFLE])
    before = int(g["clip"][1])
    items2, g2, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    assert int(g2["clip"][1]) == before
    assert (np.asarray(items2.kind) == np.asarray(items.kind)).all()


def test_without_the_pickup_intent_nothing_is_picked_up() -> None:
    items, g, nades, pos = _picker(5.0, [RIFLE, RIFLE])
    items2, _, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, False])
    )
    assert (np.asarray(items2.kind) == np.asarray(items.kind)).all()


def test_carried_magazines_of_the_same_weapon_still_load() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, RIFLE])
    carried = np.asarray(g["mags"][1]).copy()
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    assert (np.asarray(g["mags"][1]) == carried).all()
    assert carried.sum() > 0


def test_carried_magazines_of_another_weapon_do_not_load() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, OTHER])
    assert int(g["mags"][1].sum()) > 0
    items, g, _ = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    assert int(g["mags"][1].sum()) == 0


def test_a_grenade_pickup_adds_one_grenade_and_keeps_the_gun() -> None:
    pos, g = _world([(0, 0, 0), (20, 0, 0)], [RIFLE, RIFLE])
    items, g, nades = drop_on_death(no_items(), g, jnp.asarray([2, 1]), pos, jnp.asarray([True, False]))
    items = items._replace(kind=jnp.where(items.kind == FIREARM, 0, items.kind))
    clip = int(g["clip"][1])
    items, g, nades = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    assert int(nades[1]) == 2
    assert int(g["clip"][1]) == clip
    assert int(g["kit"][1]) == 1
    assert int(items.count[int(np.argmax(np.asarray(items.kind) == GRENADE))]) == 1


def test_dropped_items_never_expire_and_the_limit_is_at_least_twenty() -> None:
    items = no_items()
    pos, g = _world([(0, 0, 0)], [RIFLE])
    for _ in range(MIN_ITEM_LIMIT):
        items, g, _ = drop_on_death(items, g, jnp.asarray([0]), pos, jnp.asarray([True]))
    assert int((np.asarray(items.kind) == FIREARM).sum()) == MIN_ITEM_LIMIT
    with pytest.raises(ValueError, match="at least 20"):
        no_items(MIN_ITEM_LIMIT - 1)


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


def _look(yaw: float, pitch: float) -> Any:
    y, p = np.radians(yaw), np.radians(pitch)
    return jnp.asarray([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)], jnp.float32)


def _pickup_with_view(view: Any, distance: float = 40.0) -> bool:
    """Whether agent 1, `distance` east of the dropped gun, picks it up when looking along `view`."""
    items, g, nades, pos = _picker(distance, [RIFLE, RIFLE])
    eyes = pos + jnp.asarray([0.0, 0.0, 64.0])
    views = jnp.stack([view, view])
    before = int(g["clip"][1])
    items2, g2, _ = pickup_tick(
        items, g, nades, pos, eyes=eyes, views=views, alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    return bool((np.asarray(items2.kind) != np.asarray(items.kind)).any() or int(g2["clip"][1]) != before)


def _toward_item(distance: float = 40.0) -> Any:
    d = jnp.asarray([-distance, 0.0, -64.0], jnp.float32)
    return d / jnp.linalg.norm(d)


def test_an_item_behind_the_agent_is_not_picked_up() -> None:
    assert not _pickup_with_view(-_toward_item())


def test_an_item_beside_the_view_beyond_the_cone_is_not_picked_up() -> None:
    # Yaw off the item by just over the cone.
    aim_yaw = 180.0
    pitch = float(np.degrees(np.arctan2(64.0, 40.0)))
    assert _pickup_with_view(_look(aim_yaw, pitch))
    assert not _pickup_with_view(_look(aim_yaw + 2 * PICKUP_CONE_DEGREES, pitch))


def test_the_cone_edge_picks_up_and_just_beyond_does_not() -> None:
    base = _toward_item()

    # Rotate the view about the vertical axis by an angle about the item's own direction.
    def rotated(deg: float) -> Any:
        # Move the view in the plane spanned by the item direction and the north axis.
        north = jnp.asarray([0.0, 1.0, 0.0])
        r = np.radians(deg)
        return base * np.cos(r) + north * np.sin(r)

    assert _pickup_with_view(rotated(PICKUP_CONE_DEGREES - 0.5))
    assert not _pickup_with_view(rotated(PICKUP_CONE_DEGREES + 0.5))


def test_with_two_items_in_reach_the_aimed_one_is_taken_not_the_nearest() -> None:
    pos, g = _world([(0, 0, 0), (0, 0, 0)], [RIFLE, RIFLE])
    items = no_items()
    near, far = jnp.asarray([-36.0, 2.0, 0.0]), jnp.asarray([-40.0, 0.0, 0.0])
    items = items._replace(
        kind=items.kind.at[0].set(GRENADE).at[1].set(GRENADE),
        pos=items.pos.at[0].set(near).at[1].set(far),
        count=items.count.at[0].set(1).at[1].set(1),
    )
    eyes = jnp.asarray([[0.0, 0.0, 64.0]] * 2)
    d = far - eyes[1]
    view = d / jnp.linalg.norm(d)
    items2, _, nades = pickup_tick(
        items,
        g,
        jnp.asarray([0, 0]),
        pos,
        eyes=eyes,
        views=jnp.stack([view, view]),
        alive=jnp.asarray([False, True]),
        want=jnp.asarray([False, True]),
    )
    assert int(nades[1]) == 1
    assert int(items2.kind[1]) == FREE
    assert int(items2.kind[0]) == GRENADE


def test_a_dying_agent_drops_one_item_per_grenade_kind_held_with_its_kind() -> None:
    pos, g = _world([(0, 0, 0), (500, 0, 0)], [RIFLE, RIFLE])
    held = jnp.asarray([[2, 0, 3], [1, 1, 1]])
    items, _, left = drop_on_death(no_items(), g, held, pos, jnp.asarray([True, False]))
    nade = np.asarray(items.kind) == GRENADE
    assert sorted(
        zip(np.asarray(items.grenade_kind)[nade].tolist(), np.asarray(items.count)[nade].tolist(), strict=True)
    ) == [
        (0, 2),
        (2, 3),
    ]
    assert np.asarray(left).tolist() == [[0, 0, 0], [1, 1, 1]]


def test_a_grenade_pickup_adds_one_grenade_of_the_items_kind() -> None:
    pos, g = _world([(0, 0, 0), (20, 0, 0)], [RIFLE, RIFLE])
    items, g, nades = drop_on_death(no_items(), g, jnp.asarray([[0, 0, 4], [0, 0, 0]]), pos, jnp.asarray([True, False]))
    items = items._replace(kind=jnp.where(items.kind == FIREARM, 0, items.kind))
    _, _, nades = pickup_tick(
        items, g, nades, pos, **_aim(pos), alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
    )
    assert np.asarray(nades).tolist() == [[0, 0, 0], [0, 0, 1]]
