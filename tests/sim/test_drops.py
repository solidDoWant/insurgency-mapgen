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
    GRENADE,
    MIN_ITEM_LIMIT,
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
    items, g, _ = pickup_tick(items, g, nades, pos, alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]))
    assert int(g["clip"][1]) == 17
    assert int(g["mags"][1].sum()) == 0
    assert float(g["wait"][1]) == pytest.approx(PICKUP_SECONDS)


def test_the_held_gun_drops_in_exchange_for_the_picked_up_one() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, OTHER])
    g["clip"] = g["clip"].at[1].set(60)
    items, g, _ = pickup_tick(items, g, nades, pos, alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]))
    kinds = np.asarray(items.kind)
    slot = int(np.argmax(kinds == FIREARM))
    assert int(g["kit"][1]) == 0
    assert int(items.gun[slot]) == 1
    assert int(items.rounds[slot]) == 60


def test_out_of_range_nothing_is_picked_up() -> None:
    items, g, nades, pos = _picker(PICKUP_RANGE + 0.5, [RIFLE, RIFLE])
    before = int(g["clip"][1])
    items2, g2, _ = pickup_tick(items, g, nades, pos, alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]))
    assert int(g2["clip"][1]) == before
    assert (np.asarray(items2.kind) == np.asarray(items.kind)).all()


def test_without_the_pickup_intent_nothing_is_picked_up() -> None:
    items, g, nades, pos = _picker(5.0, [RIFLE, RIFLE])
    items2, _, _ = pickup_tick(items, g, nades, pos, alive=jnp.asarray([False, True]), want=jnp.asarray([False, False]))
    assert (np.asarray(items2.kind) == np.asarray(items.kind)).all()


def test_carried_magazines_of_the_same_weapon_still_load() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, RIFLE])
    carried = np.asarray(g["mags"][1]).copy()
    items, g, _ = pickup_tick(items, g, nades, pos, alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]))
    assert (np.asarray(g["mags"][1]) == carried).all()
    assert carried.sum() > 0


def test_carried_magazines_of_another_weapon_do_not_load() -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, OTHER])
    assert int(g["mags"][1].sum()) > 0
    items, g, _ = pickup_tick(items, g, nades, pos, alive=jnp.asarray([False, True]), want=jnp.asarray([False, True]))
    assert int(g["mags"][1].sum()) == 0


def test_a_grenade_pickup_adds_one_grenade_and_keeps_the_gun() -> None:
    pos, g = _world([(0, 0, 0), (20, 0, 0)], [RIFLE, RIFLE])
    items, g, nades = drop_on_death(no_items(), g, jnp.asarray([2, 1]), pos, jnp.asarray([True, False]))
    items = items._replace(kind=jnp.where(items.kind == FIREARM, 0, items.kind))
    clip = int(g["clip"][1])
    items, g, nades = pickup_tick(
        items, g, nades, pos, alive=jnp.asarray([False, True]), want=jnp.asarray([False, True])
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
