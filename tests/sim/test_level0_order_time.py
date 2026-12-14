"""With an order, level 0's `time` term grades the time taken against the path length over the ordered stance and
gait speed, and the cost per round applies only when the order says fire = no."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, RUN_SPEED, SPRINT_SPEED, WALK_SPEED

TIME_WEIGHT = 0.5
SHOT_WEIGHT = 0.3
SMALL = Level0Config(
    batch=8,
    episode_seconds=2.0,
    map_seeds=2,
    orders=True,
    reward_weights={"path_error": 0.01, "hit": 1.0, "time": TIME_WEIGHT, "shot": SHOT_WEIGHT},
)


def _ordered(speed: float, crouch: bool, fire: bool = False) -> tuple[level0env.Level0State, object]:
    state, obs = reset(jax.random.key(3), SMALL)
    shape = state.step.shape
    order = state.order._replace(
        speed=jnp.full(shape, speed, jnp.float32),
        crouch=jnp.full(shape, crouch),
        fire=jnp.full(shape, fire),
    )
    return state._replace(order=order), obs


def _time_paid(state: level0env.Level0State, obs: object) -> np.ndarray:
    action = scripted_policy(obs, jax.random.key(0))  # type: ignore[arg-type]
    free = state._replace(weights=state.weights.at[:, 3].set(0.0))
    return np.asarray(step(free, action).reward - step(state, action).reward)


@pytest.mark.parametrize(
    ("speed", "crouch", "gait"),
    [
        (WALK_SPEED, False, WALK_SPEED),
        (RUN_SPEED, False, RUN_SPEED),
        (SPRINT_SPEED, False, SPRINT_SPEED),
        (WALK_SPEED, True, CROUCH_WALK_SPEED),
        (RUN_SPEED, True, CROUCH_RUN_SPEED),
    ],
)
def test_a_bot_that_takes_the_path_over_gait_speed_seconds_gets_a_time_ratio_of_one(
    speed: float, crouch: bool, gait: float
) -> None:
    state, obs = _ordered(speed, crouch)
    ideal = np.asarray(level0env.ideal_seconds(state))
    path = RUN_SPEED * np.asarray(state.steps) * np.asarray(state.dt) * level0env.GOAL_FRACTION
    np.testing.assert_allclose(ideal, path / gait, rtol=1e-5)
    # The cost of a step is the weight times its share of the ideal time: the steps of exactly the ideal time
    # pay the weight once, the ratio 1.
    per_step = _time_paid(state, obs)
    expected = TIME_WEIGHT * np.asarray(state.dt) / ideal * ~np.asarray(state.reached)
    np.testing.assert_allclose(per_step, expected, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(per_step * ideal / np.asarray(state.dt), TIME_WEIGHT, rtol=1e-4)


def test_the_time_term_reads_the_order_and_not_the_urgency() -> None:
    walk, obs = _ordered(WALK_SPEED, False)
    run, _ = _ordered(RUN_SPEED, False)
    slow, fast = _time_paid(walk, obs), _time_paid(run, obs)
    np.testing.assert_allclose(fast / slow, RUN_SPEED / WALK_SPEED, rtol=1e-4)
    state, _ = reset(jax.random.key(3), replace(SMALL, urgency=True, orders=False))
    assert state.urgency is not None
    assert not hasattr(level0env, "_time_weight")


def _shot_paid(state: level0env.Level0State, obs: object) -> np.ndarray:
    action = scripted_policy(obs, jax.random.key(0))._replace(fire=jnp.ones(state.step.shape, jnp.bool_))  # type: ignore[arg-type]
    free = state._replace(weights=state.weights.at[:, 6].set(0.0))
    return np.asarray(step(free, action).reward - step(state, action).reward)


def test_the_cost_per_round_is_charged_under_fire_no_and_zero_under_fire_yes() -> None:
    no, obs = _ordered(RUN_SPEED, False, fire=False)
    yes, _ = _ordered(RUN_SPEED, False, fire=True)
    # A round that hits is not charged, so some episodes pay nothing; the others pay the weight for the round.
    paid = _shot_paid(no, obs)
    assert (paid > 0).sum() >= 4
    np.testing.assert_allclose(paid[paid > 0], SHOT_WEIGHT, rtol=1e-5)
    np.testing.assert_allclose(_shot_paid(yes, obs), 0.0, atol=1e-9)
