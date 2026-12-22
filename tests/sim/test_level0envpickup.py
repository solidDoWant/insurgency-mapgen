"""The `pickup_done` reward term: paid once when level 0 picks up the ordered item within the search limit."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import level0env, level0order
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
    # The press counts in the step that it is made: no input delay.
    return level0env.with_order(state, order)._replace(
        motors=motors,
        pickup_search=jnp.full(2, search, jnp.float32),
        decision_noise=jnp.zeros_like(state.decision_noise),
    )


def _presses(use: bool = True, fire: bool = False) -> Any:
    """Both bots stand still; they press use, fire, both or nothing."""
    return idle_intents(2)._replace(use=jnp.full(2, use), fire=jnp.full(2, fire))


def _reward(state: Level0State, use: bool = True) -> np.ndarray:
    return np.asarray(level0env.step(state, _presses(use)).reward)


# The use search takes an item on the view's line within reach, at the height of the eye less its box middle.
IN_VIEW = (40.0, 0.0, 0.0)


def test_picking_up_the_ordered_item_in_view_within_the_limit_pays_the_weight() -> None:
    assert _reward(_placed(IN_VIEW)) == pytest.approx([3.0, 3.0], abs=1e-4)


def test_a_bot_that_does_not_press_use_takes_nothing() -> None:
    result = level0env.step(_placed(IN_VIEW), _presses(use=False))
    assert not np.asarray(result.state.picked).any()
    assert np.asarray(result.reward) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_an_item_behind_the_bot_pays_nothing() -> None:
    assert _reward(_placed((-40.0, 0.0, 0.0))) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_an_item_out_of_reach_pays_nothing() -> None:
    assert _reward(_placed((200.0, 0.0, 0.0))) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_a_pickup_after_the_search_limit_pays_nothing() -> None:
    assert _reward(_placed(IN_VIEW, search=0.0)) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_an_order_without_a_pickup_pays_nothing() -> None:
    assert _reward(_placed(IN_VIEW, has_pickup=False)) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_the_pickup_is_paid_once() -> None:
    first = level0env.step(_placed(IN_VIEW), _presses())
    assert np.asarray(first.state.picked).all()
    again = level0env.step(first.state, _presses())
    assert np.asarray(again.reward) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_the_term_is_a_reward_term_that_a_config_may_weight() -> None:
    assert "pickup_done" in level0env.REWARD_TERMS
    assert replace(CONFIG, reward_weights={"path_error": 0.1, "hit": 1.0}).reward_weights.get("pickup_done") is None


@pytest.mark.parametrize(
    ("has_pickup", "distance", "throws", "used", "fired"),
    [
        (True, 40.0, False, True, False),  # within reach the pickup wins over the shot
        (True, 200.0, False, True, True),  # out of reach the bot may still fight
        (True, 40.0, True, False, True),  # a throw puts the pickup off
        (False, 40.0, False, False, True),  # nothing was ordered: the press takes no item
    ],
)
def test_a_use_press_counts_for_an_ordered_pickup_and_stops_a_shot_within_reach(
    has_pickup: bool, distance: float, throws: bool, used: bool, fired: bool
) -> None:
    here = jnp.zeros(3, jnp.float32)
    order = _blank(here, None)._replace(
        has_pickup=jnp.bool_(has_pickup),
        pickup_point=jnp.asarray([distance, 0.0, 0.0], jnp.float32),
        throw_kind=jnp.int32(0 if throws else -1),
        throw_area=jnp.int32(1 if throws else -1),
    )
    context: Any = None  # the row reads only the order
    applied = level0order.row_25(order, context)[0]
    pressed = jax.tree.map(lambda a: a[0], _presses(fire=True))
    played = level0order.with_use(pressed, applied, here)
    assert (bool(played.use), bool(played.fire)) == (used, fired)
