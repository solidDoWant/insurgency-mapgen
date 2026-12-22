"""Level 0's pickup state under the order rules: the use search takes an item, and the order ends done or not found."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.jaxdrops import FIREARM, FREE, GRENADE, ItemTables, use_pick
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT, IntentArrays, idle_intents
from mapgen.sim.level0hook import Level0Carry, Level0Input, level0_carry, scripted_level0, under_order_rules
from mapgen.sim.level0order import (
    PICKUP_DONE,
    PICKUP_NONE,
    PICKUP_NOT_FOUND,
    PICKUP_UNDER_WAY,
    Order,
    item_aim_point,
    order_from_intents,
    to_intents,
)

POINT = (30.0, 0.0, 0.0)


def _order(kind: int | None = GRENADE, point: tuple[float, float, float] = POINT, has: bool = True) -> Order:
    one = jax.tree.map(lambda leaf: leaf[0], idle_intents(1))
    return order_from_intents(
        one,
        primitive_hold=jnp.float32(0.0),
        has_pickup=jnp.asarray(has),
        pickup_point=jnp.asarray(point, jnp.float32),
        pickup_status=jnp.int32(PICKUP_NONE),
    )._replace(pickup_kind=None if kind is None else jnp.int32(kind))


def _own(position: tuple[float, float, float], view: tuple[float, float], now: float, picked: int) -> Level0Input:
    return Level0Input(
        position=jnp.asarray(position, jnp.float32),
        view=jnp.asarray(view, jnp.float32),
        velocity=jnp.zeros(3, jnp.float32),
        crouched=jnp.asarray(False),
        ammo_estimate=jnp.float32(30.0),
        reloading=jnp.asarray(False),
        weapon_ready=jnp.asarray(True),
        rays=jnp.zeros((4, 2), jnp.float32),
        now=jnp.float32(now),
        sprint_time=jnp.float32(0.0),
        round_by_round=jnp.asarray(False),
        throw_point=jnp.zeros(3, jnp.float32),
        picked_kind=jnp.int32(picked),
    )


def _seen(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """A level 0 that carries out exactly the order it is given."""
    del params, carry, own
    return to_intents(order), ()


def _items(*rows: tuple[int, tuple[float, float, float]]) -> ItemTables:
    n = len(rows)
    return ItemTables(
        kind=jnp.asarray([k for k, _ in rows], jnp.int32),
        pos=jnp.asarray([p for _, p in rows], jnp.float32),
        gun=jnp.zeros(n, jnp.int32),
        rounds=jnp.zeros(n, jnp.int32),
        count=jnp.ones(n, jnp.int32),
        grenade_kind=jnp.zeros(n, jnp.int32),
    )


def _used(items: ItemTables, position: tuple[float, float, float], view: tuple[float, float]) -> int:
    """The kind of the item the game's use search takes for a standing bot at `position` with `view`, -1 for none."""
    yaw, pitch = math.radians(view[0]), math.radians(view[1])
    direction = jnp.asarray([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    eye = jnp.asarray(position, jnp.float32) + jnp.asarray([0.0, 0.0, STAND_EYE_HEIGHT])
    take, slot = use_pick(items, eye, direction, jnp.ones(items.kind.shape[0], jnp.bool_))
    return int(items.kind[slot]) if bool(take) else -1


def _aim(position: tuple[float, float, float], item: tuple[float, float, float]) -> tuple[float, float]:
    """The yaw and pitch (degrees) from a standing bot's eye at `position` to the middle of an item at `item`."""
    dx, dy = item[0] - position[0], item[1] - position[1]
    dz = item[2] + 2.0 - (position[2] + STAND_EYE_HEIGHT)
    return math.degrees(math.atan2(dy, dx)), math.degrees(math.atan2(dz, math.hypot(dx, dy)))


def _step(carry: Level0Carry, order: Order, own: Level0Input) -> Level0Carry:
    _, after = under_order_rules(_seen)(None, carry, own, order)
    result: Level0Carry = after
    return result


def test_an_item_of_the_ordered_kind_at_the_point_is_picked_up_and_the_order_is_done() -> None:
    order, here = _order(GRENADE), (0.0, 0.0, 0.0)
    view = _aim(here, POINT)
    carry = _step(level0_carry(), order, _own(here, view, 0.0, -1))
    assert int(carry.pickup_status) == PICKUP_UNDER_WAY
    picked = _used(_items((GRENADE, POINT)), here, view)
    assert picked == GRENADE
    carry = _step(carry, order, _own(here, view, TICK, picked))
    assert int(carry.pickup_status) == PICKUP_DONE
    # Done holds while the order stays, though nothing more is taken.
    carry = _step(carry, order, _own(here, view, 2 * TICK, -1))
    assert int(carry.pickup_status) == PICKUP_DONE


def test_level_0_reads_its_own_pickup_status_in_the_order() -> None:
    def tells(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[Any, Any]:
        del params, carry, own
        return to_intents(order), order.pickup_status

    order, here = _order(GRENADE), (0.0, 0.0, 0.0)
    ruled, view = under_order_rules(tells), _aim(here, POINT)
    _, carry = ruled(None, level0_carry(jnp.int32(0)), _own(here, view, 0.0, -1), order)
    assert int(carry.net) == PICKUP_UNDER_WAY
    _, carry = ruled(None, carry, _own(here, view, TICK, GRENADE), order)
    assert int(carry.net) == PICKUP_DONE


def test_an_item_of_the_ordered_kind_off_the_point_is_done_once_the_bot_aims_at_it() -> None:
    order, item = _order(GRENADE), (30.0, 50.0, 0.0)
    items = _items((GRENADE, item))
    # At the point, looking along +x, the use search finds nothing: the search is under way.
    ahead = (0.0, 0.0)
    assert _used(items, POINT, ahead) == -1
    carry = _step(level0_carry(), order, _own(POINT, ahead, 0.0, -1))
    assert int(carry.pickup_status) == PICKUP_UNDER_WAY
    # Level 0 turns its view onto the item and uses it within the search seconds.
    onto = _aim(POINT, item)
    picked = _used(items, POINT, onto)
    assert picked == GRENADE
    carry = _step(carry, order, _own(POINT, onto, 1.0, picked))
    assert int(carry.pickup_status) == PICKUP_DONE


def test_taking_an_item_of_another_kind_leaves_the_order_under_way() -> None:
    order, here = _order(GRENADE), (0.0, 0.0, 0.0)
    view = _aim(here, POINT)
    # The game's use search takes the gun it aims at, whatever the order named.
    picked = _used(_items((FREE, (0.0, 90.0, 0.0)), (FIREARM, POINT)), here, view)
    assert picked == FIREARM
    carry = _step(level0_carry(), order, _own(here, view, 0.0, -1))
    carry = _step(carry, order, _own(here, view, TICK, picked))
    assert int(carry.pickup_status) == PICKUP_UNDER_WAY
    # An order of no given kind is done by any item.
    any_kind = _order(None)
    carry = _step(level0_carry(), any_kind, _own(here, view, 0.0, -1))
    carry = _step(carry, any_kind, _own(here, view, TICK, picked))
    assert int(carry.pickup_status) == PICKUP_DONE


def test_the_search_ends_not_found_one_tick_after_its_two_seconds_at_the_point() -> None:
    order, far = _order(GRENADE), (500.0, 0.0, 0.0)
    carry = level0_carry()
    # Away from the point the search clock does not run, however long the walk.
    for now in (0.0, 3.0, 6.0):
        carry = _step(carry, order, _own(far, (0.0, 0.0), now, -1))
        assert int(carry.pickup_status) == PICKUP_UNDER_WAY
    start = 7.0
    carry = _step(carry, order, _own(POINT, (0.0, 0.0), start, -1))
    at_limit = _step(carry, order, _own(POINT, (0.0, 0.0), start + 2.0, -1))
    assert int(at_limit.pickup_status) == PICKUP_UNDER_WAY
    past = _step(at_limit, order, _own(POINT, (0.0, 0.0), start + 2.0 + TICK, -1))
    assert int(past.pickup_status) == PICKUP_NOT_FOUND
    # A new pickup point starts a new order; no pickup clears the state.
    other = _step(past, _order(GRENADE, (90.0, 0.0, 0.0)), _own(POINT, (0.0, 0.0), start + 3.0, -1))
    assert int(other.pickup_status) == PICKUP_UNDER_WAY
    cleared = _step(other, _order(has=False), _own(POINT, (0.0, 0.0), start + 4.0, -1))
    assert int(cleared.pickup_status) == PICKUP_NONE


def test_a_bot_presses_use_until_the_pickup_is_done_and_not_after() -> None:
    # The gun it held lies at its feet then: a further press would take it back.
    order, here = _order(GRENADE), (0.0, 0.0, 0.0)
    view = _aim(here, POINT)
    level0 = under_order_rules(scripted_level0)
    pressed, carry = [], level0_carry()
    for step, picked in enumerate((-1, GRENADE, -1)):
        intents, carry = level0((), carry, _own(here, view, step * TICK, picked), order)
        pressed.append(bool(intents.use))
    assert pressed == [True, False, False]


@pytest.mark.parametrize("distance", [20.0, 40.0, 60.0])
def test_the_aim_of_a_pickup_order_puts_the_use_search_on_the_item(distance: float) -> None:
    here, item = (0.0, 0.0, 0.0), (distance, 0.0, 0.0)
    x, _, z = (float(v) for v in item_aim_point(item))
    # The motor turns the view as seen from the feet.
    view = (0.0, math.degrees(math.atan2(z, x)))
    assert _used(_items((GRENADE, item)), here, view) == GRENADE
