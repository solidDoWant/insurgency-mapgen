"""The `pickup_done` reward term: paid once when level 0 picks up the ordered item within the search limit."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import level0env
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, Level0State
from mapgen.sim.level0orderinput import _blank

CONFIG = Level0Config(
    batch=2,
    episode_seconds=1.0,
    map_seeds=2,
    orders=True,
    guns="full",
    reward_weights={"path_error": 0.0, "hit": 0.0, "pickup_done": 3.0},
)


def _placed(item_offset: tuple[float, float, float], *, search: float = 10.0, has_pickup: bool = True) -> Level0State:
    """An episode batch whose bots stand with the ordered item `item_offset` from them, view along +x."""
    state = level0env.reset(jax.random.key(3), CONFIG)[0]
    motors = state.motors
    learner = jax.tree.map(lambda a: a[:, level0env.LEARNER], motors)
    point = learner.position + jnp.asarray(item_offset, jnp.float32)
    one: Any = _blank(jnp.zeros(3, jnp.float32), None)._replace(has_pickup=jnp.bool_(has_pickup))
    order = jax.tree.map(lambda leaf: jnp.stack([jnp.asarray(leaf)] * 2), one)
    order = order._replace(pickup_point=point)
    # The bot looks along +x, tipped down to the item when the item lies ahead (the item is on the floor).
    pitch = jnp.degrees(jnp.arctan2(-(EYE_HEIGHT - 2.0), item_offset[0])) if item_offset[0] > 0 else 0.0
    motors = motors._replace(
        yaw=motors.yaw.at[:, level0env.LEARNER].set(0.0), pitch=motors.pitch.at[:, level0env.LEARNER].set(pitch)
    )
    return level0env.with_order(state, order)._replace(motors=motors, pickup_search=jnp.full(2, search, jnp.float32))


def _reward(state: Level0State) -> np.ndarray:
    return np.asarray(level0env.step(state, idle_intents(2)).reward)


# The use search takes an item on the view's line within reach, at the height of the eye less its box middle.
IN_VIEW = (40.0, 0.0, 0.0)


def test_picking_up_the_ordered_item_in_view_within_the_limit_pays_the_weight() -> None:
    assert _reward(_placed(IN_VIEW)) == pytest.approx([3.0, 3.0], abs=1e-4)


def test_an_item_behind_the_bot_pays_nothing() -> None:
    assert _reward(_placed((-40.0, 0.0, 0.0))) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_an_item_out_of_reach_pays_nothing() -> None:
    assert _reward(_placed((200.0, 0.0, 0.0))) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_a_pickup_after_the_search_limit_pays_nothing() -> None:
    assert _reward(_placed(IN_VIEW, search=0.0)) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_an_order_without_a_pickup_pays_nothing() -> None:
    assert _reward(_placed(IN_VIEW, has_pickup=False)) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_the_pickup_is_paid_once() -> None:
    first = level0env.step(_placed(IN_VIEW), idle_intents(2))
    assert np.asarray(first.state.picked).all()
    again = level0env.step(first.state, idle_intents(2))
    assert np.asarray(again.reward) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_the_term_is_a_reward_term_that_a_config_may_weight() -> None:
    assert "pickup_done" in level0env.REWARD_TERMS
    assert replace(CONFIG, reward_weights={"path_error": 0.1, "hit": 1.0}).reward_weights.get("pickup_done") is None
