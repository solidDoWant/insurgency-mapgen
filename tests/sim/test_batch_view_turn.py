"""The batch view that the flash uses turns toward what the bot would look at, at a limited speed."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import turned_view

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
