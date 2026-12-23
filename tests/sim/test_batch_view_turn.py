"""The batch view that the flash uses turns toward what the bot would look at, at a limited speed."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import remembered_view_point, turned_view

POSITIONS = jnp.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]], jnp.float32)
NONE = jnp.zeros((3, 3), bool)
POINT = jnp.array([[-100.0, 0.0, 0.0]] * 3, jnp.float32)  # due west: pi
BIG = 10.0


def _view(sight: jnp.ndarray, remembered: bool, last: jnp.ndarray, limit: float = BIG) -> np.ndarray:
    yaw = jnp.zeros(3, jnp.float32)
    return np.asarray(
        turned_view(jnp, yaw, last, POSITIONS, sight, point=POINT, remembered=jnp.full(3, remembered), max_turn=limit)
    )


def test_the_view_prefers_the_nearest_seen_enemy_then_the_remembered_point_then_the_move() -> None:
    still = POSITIONS
    moved = POSITIONS - jnp.array([0.0, 100.0, 0.0])  # moved north (+y): yaw pi/2
    sees = NONE.at[0, 2].set(True)  # sees agent 2, due north
    enemy = _view(sees, True, moved)
    assert np.isclose(enemy[0], np.pi / 2)
    memory = _view(NONE, True, moved)
    assert np.isclose(abs(memory[1]), np.pi)
    movement = _view(NONE, False, moved)
    assert np.allclose(movement, np.pi / 2)
    keeps = _view(NONE, False, still)
    assert np.allclose(keeps, 0.0)


def test_the_view_turns_at_most_the_limit_in_one_tick_the_short_way() -> None:
    sees = NONE.at[0, 2].set(True)  # due north: pi/2 away from a yaw of 0
    assert np.isclose(_view(sees, False, POSITIONS, 0.3)[0], 0.3)
    # A target just past the back turns through the nearer side, not the long way round.
    yaw = jnp.full(3, 3.0, jnp.float32)
    got = np.asarray(
        turned_view(jnp, yaw, POSITIONS, POSITIONS, NONE, point=POINT, remembered=jnp.ones(3, bool), max_turn=0.3)
    )
    assert np.allclose(got[:2], np.pi, atol=1e-3)  # a turn of 0.1416 reaches the point, inside the limit
    assert np.isclose(got[2], 3.3)  # agent 2 is 0.93 away the short way round and turns the limit


def test_a_view_that_no_tick_gave_yet_looks_at_an_enemy_at_once() -> None:
    sees = NONE.at[0, 2].set(True)  # due north: pi/2 away from a yaw of 0
    first = _view(sees, False, jnp.full((3, 3), jnp.nan), 0.3)
    assert np.allclose(first, [np.pi / 2, 0.0, 0.0])


def test_a_heard_shot_newer_than_the_last_sighting_is_where_the_view_looks_inside_the_memory() -> None:
    seen = jnp.array([[1.0, 0.0, 0.0]] * 3, jnp.float32)
    heard = jnp.array([[0.0, 5.0, 0.0]] * 3, jnp.float32)
    tick = jnp.int32(1000)
    # The sighting is 4 s old, the shot 1 s old: the shot wins.
    point, inside = remembered_view_point(
        jnp, tick, 10.0, seen_tick=jnp.full(3, 800), seen_point=seen, heard_tick=jnp.full(3, 950), heard_point=heard
    )
    assert np.allclose(np.asarray(point), np.asarray(heard))
    assert np.asarray(inside).all()
    # The sighting is newer: it wins.
    point, _ = remembered_view_point(
        jnp, tick, 10.0, seen_tick=jnp.full(3, 990), seen_point=seen, heard_tick=jnp.full(3, 950), heard_point=heard
    )
    assert np.allclose(np.asarray(point), np.asarray(seen))


def test_a_memory_is_inside_exactly_up_to_the_memory_time_and_never_when_nothing_was_perceived() -> None:
    seen = jnp.zeros((3, 3), jnp.float32)
    ticks_ago = round(10.0 / TICK)  # exactly the memory
    for age, expected in ((ticks_ago, True), (ticks_ago + 1, False)):
        _, inside = remembered_view_point(
            jnp, jnp.int32(5000), 10.0, seen_tick=jnp.full(3, 5000 - age), seen_point=seen
        )
        assert bool(np.asarray(inside).all()) is expected
    _, never = remembered_view_point(jnp, jnp.int32(5), 10.0, seen_tick=jnp.full(3, -1), seen_point=seen)
    assert not np.asarray(never).any()
