"""The gun rows of a level-1 bot: they follow the gun in hand, name no slot, and their order means nothing."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1guns
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1guns import FIELDS, ROWS, gun_rows, places, row_order, split_tail, tail
from tests.sim.test_gun_list import GUNS, PISTOL, RIFLE, SHOTGUN, _batch, _pick_up, _switch

LOADED, IN_HAND = FIELDS.index("loaded"), FIELDS.index("in_hand")
STATS = len(FIELDS) - 4


def _rows(batch: JaxBatch, place: Any = None) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The rows of the shooter. The stats of catalogue row k are all k + 1, so a row tells which gun it shows."""
    engage = batch.hooks[GUNS]
    assert isinstance(engage, JaxEngagement)
    assert engage._guns is not None
    count = len(np.asarray(engage._guns.magazine))
    stats = np.repeat(np.arange(1.0, count + 1)[:, None], STATS, axis=1)
    order = np.broadcast_to(np.arange(ROWS) if place is None else place, (1, 2, ROWS))
    rows, mask = gun_rows(batch.hook_state[GUNS], engage._guns, stats, order)
    return rows[0, 0], mask[0, 0]


def _check_in_hand(batch: JaxBatch) -> int:
    """The row marked "in hand" has the stats and the rounds of the gun that fires. Returns its catalogue row."""
    rows, mask = _rows(batch)
    (held,) = np.flatnonzero(rows[:, IN_HAND])
    assert mask[held]
    gun = {k: np.asarray(v)[0, 0] for k, v in batch.hook_state[GUNS].items() if k in ("gun_kit", "gun_estimate")}
    engage = batch.hooks[GUNS]
    assert isinstance(engage, JaxEngagement)
    assert engage._guns is not None
    row = int(np.asarray(batch.state["gun_row"])[0, 0])
    assert row == int(gun["gun_kit"])
    assert (rows[held, :STATS] == row + 1).all()
    magazine = int(np.asarray(engage._guns.magazine)[row])
    np.testing.assert_allclose(rows[held, LOADED] * magazine, gun["gun_estimate"], rtol=1e-6)
    return row


def test_the_row_in_hand_follows_a_switch_a_pickup_and_a_respawn() -> None:
    batch = _batch(RIFLE, SHOTGUN)
    batch.step()
    first = _check_in_hand(batch)
    _switch(batch, 1)
    second = _check_in_hand(batch)
    _pick_up(batch)
    third = _check_in_hand(batch)
    batch.state["respawns"] = np.asarray(batch.state["respawns"]) + np.asarray([[1, 0]], np.int32)
    batch.step()
    assert _check_in_hand(batch) == first
    assert len({first, second, third}) == 3


def test_each_carried_gun_has_a_row_with_its_own_rounds_and_an_empty_place_none() -> None:
    batch = _batch(RIFLE, PISTOL)
    batch.step()
    batch.hook_state[GUNS]["gun_list_estimate"] = np.asarray([[[99.0, 5.0, 99.0, 0.0], [0.0] * ROWS]], np.float32)
    rows, mask = _rows(batch)
    assert mask.tolist() == [True, True, False, False]
    assert rows[0, LOADED] == 1.0  # a full rifle, whatever the list says of the gun in hand
    assert 0.0 < rows[1, LOADED] < 1.0
    assert not rows[2:].any()


def test_the_order_of_the_rows_differs_between_bots_and_lives_and_moves_whole_rows() -> None:
    order = row_order(3, 40, 2)
    first, later = places(order, np.zeros((40, 2), int)), places(order, np.ones((40, 2), int))
    assert (np.sort(first, axis=-1) == np.arange(ROWS)).all()
    assert (first[:, 0] != first[:, 1]).any()
    assert (first != later).any()
    batch = _batch(RIFLE, SHOTGUN, PISTOL)
    batch.step()
    rows, _ = _rows(batch)
    shuffled, _ = _rows(batch, place=[2, 0, 1, 3])
    assert (shuffled == rows[[2, 0, 1, 3]]).all()


def test_a_theater_that_swaps_the_slots_gives_the_same_rows() -> None:
    """The slots set the order of the gun list. With the same gun in hand the rows are the same set."""
    one, other = _batch(RIFLE, PISTOL), _batch(PISTOL, RIFLE)
    _switch(other, 1)
    one.step()

    def seen(batch: JaxBatch) -> list[tuple[str, float, float]]:
        dealt: Any = batch.hooks[0]
        rows, mask = _rows(batch)
        return sorted(
            (dealt.table.names[int(r[0]) - 1].weapon, float(r[LOADED]), float(r[IN_HAND])) for r in rows[mask]
        )

    assert seen(one) == seen(other)
    assert not [name for name in (*FIELDS, *level1guns.ENEMY_FIELDS) if "primary" in name or "secondary" in name]


def test_shuffled_rows_give_the_same_move_and_the_same_choice_of_gun() -> None:
    rng = np.random.default_rng(0)
    areas, mask = jnp.asarray(rng.random((2, 1, 4, 5)), jnp.float32), jnp.ones((2, 1, 4), jnp.bool_)
    flat = jnp.asarray(rng.random((2, 1, 7)), jnp.float32)
    rows = jnp.asarray(rng.random((2, 1, ROWS, len(FIELDS))), jnp.float32)
    real = jnp.asarray([[[True, True, False, False]], [[True, True, True, True]]])
    net = AreaNet(action_heads=True, switch=True, guns=True)
    order = jnp.asarray([2, 0, 1, 3])
    straight = jnp.concatenate([flat, tail(rows, real)], axis=-1)
    shuffled = jnp.concatenate([flat, tail(rows[..., order, :], real[..., order])], axis=-1)
    params = net.init(jax.random.key(0), areas, mask, straight)
    a: Any = net.apply(params, areas, mask, straight)
    b: Any = net.apply(params, areas, mask, shuffled)
    np.testing.assert_allclose(a[0], b[0], atol=1e-5)
    switch, moved = np.asarray(a[2]["switch"]), np.asarray(b[2]["switch"])
    np.testing.assert_allclose(moved[..., 0], switch[..., 0], atol=1e-5)
    np.testing.assert_allclose(moved[..., 1:], switch[..., 1:][..., np.asarray(order)], atol=1e-5)
    assert np.ptp(switch[..., 1:], axis=-1).min() > 1e-4
    back, back_rows, back_mask = split_tail(straight)
    assert (np.asarray(back) == np.asarray(flat)).all()
    assert (np.asarray(back_rows) == np.asarray(rows)).all()
    assert (np.asarray(back_mask) == np.asarray(real)).all()
