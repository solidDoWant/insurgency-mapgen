"""The movement exam grades the ordered speed, stance and path of each episode."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, level0order, movementexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import REACH_RADIUS, Level0Config, Observation, scripted_policy, walking_policy
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, RUN_SPEED, WALK_SPEED
from tests.sim.test_movementexam import SEED, _maps, _stands_still

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

TRAINING = Level0Config(episode_seconds=5.0, orders=True, order_stage="movement", crouch=True)


def _follows_the_order(obs: Observation, key: jax.Array) -> IntentArrays:
    """The walking controller at the ordered speed and in the ordered stance."""
    assert obs.order is not None
    return walking_policy(obs, key)._replace(speed=obs.order.speed, crouch=obs.order.crouch)


def _ignores_the_order(obs: Observation, key: jax.Array) -> IntentArrays:
    """The walking controller at the run speed, standing, whatever the order says."""
    batch = obs.time.shape[0]
    return walking_policy(obs, key)._replace(
        speed=jnp.full(batch, RUN_SPEED, jnp.float32), crouch=jnp.zeros(batch, jnp.bool_)
    )


def _half_stand_still(obs: Observation, key: jax.Array) -> IntentArrays:
    """Follows the order in every second episode and stands still in the others."""
    walks = _follows_the_order(obs, key)
    return walks._replace(has_move_point=walks.has_move_point & (jnp.arange(obs.time.shape[0]) % 2 == 0))


@functools.cache
def _episodes(policy: object) -> list[dict[str, Any]]:
    # Enough episodes for about 30 of each ordered gait.
    config = movementexam.exam_config(TRAINING, _maps(), 192, holdout=True)
    return movementexam.play(policy, config, SEED)  # type: ignore[arg-type]


@functools.cache
def _sit(policy: object) -> dict[str, float]:
    return movementexam.scores(_episodes(policy))


def test_a_policy_that_follows_the_order_holds_its_speed_and_stance() -> None:
    scores = _sit(_follows_the_order)
    for gait in movementexam.GAITS:
        # A sprint speeds up for the first half second and ends in one or two seconds, or slows down in the bends.
        assert scores[f"speed_held_{gait}"] >= (0.4 if gait == "stand_sprint" else 0.8), gait
    assert scores["stance_held"] >= 0.9


def test_the_motor_holds_the_ordered_speed_and_stance_whatever_the_policy_asks() -> None:
    # The speed and the stance are the order's, applied by the motor: a policy that asks for the run speed standing
    # still goes at the ordered gait.
    followed, ignored = _sit(_follows_the_order), _sit(_ignores_the_order)
    for gait in ("stand_walk", "crouch_walk", "crouch_run"):
        assert ignored[f"speed_held_{gait}"] >= 0.8, gait
        assert ignored[f"speed_held_{gait}"] == pytest.approx(followed[f"speed_held_{gait}"], abs=0.05)
    assert ignored["stance_held_crouch_walk"] >= 0.9


def test_the_time_ratio_is_the_time_over_the_ideal_seconds_of_the_episodes_that_arrived() -> None:
    scores = _sit(_follows_the_order)
    # A bot that goes as ordered takes at most about the ideal time to come within reach of the goal, whatever the
    # gait. A route that turns back on itself passes near its goal before its end, so the bot can arrive much sooner.
    assert scores["time_ratio"] <= 1.05
    for gait in movementexam.GAITS:
        assert scores[f"time_ratio_{gait}"] <= 1.1, gait
    # But it never arrives sooner than the ordered speed takes over the straight way. Only flat ways are counted: the
    # ideal measures a slope along its surface, and the motor goes at the ordered speed over the ground plan. Two steps
    # are for the change of the stance, which starts at the speed of the old one.
    walked = [e for e in _episodes(_follows_the_order) if e["reached"] and e["kind"] == "flat"]
    timed = [e for e in walked if e["ideal_seconds"] > 2 * TRAINING.dt]
    assert len(timed) > 20
    for e in timed:
        pace = (e["goal_distance"] - REACH_RADIUS) / e["ideal_seconds"]
        assert e["time"] + 2 * TRAINING.dt >= (e["start_distance"] - REACH_RADIUS) / pace, e
    # A walk order met with a run request still takes the walk's time: the motor holds the ordered speed.
    assert _sit(_ignores_the_order)["time_ratio_stand_walk"] == pytest.approx(scores["time_ratio_stand_walk"], rel=0.1)


@pytest.mark.parametrize(
    ("speed", "crouch", "label"),
    [
        (WALK_SPEED, False, "stand_walk"),
        (RUN_SPEED, False, "stand_run"),
        (CROUCH_WALK_SPEED, True, "crouch_walk"),
        (CROUCH_RUN_SPEED, True, "crouch_run"),
    ],
)
def test_each_ordered_gait_has_its_label(speed: float, crouch: bool, label: str) -> None:
    assert movementexam.gait_label(speed, crouch) == label


def test_the_scores_of_a_run_without_orders_have_no_order_numbers() -> None:
    scores = movementexam.sit(scripted_policy, replace(TRAINING, orders=False), SEED, _maps())
    assert not [k for k in scores if k.startswith(("speed_held", "stance_held", "time_ratio"))]


def test_the_order_scores_are_the_same_bytes_for_a_seed() -> None:
    first = movementexam.sit(_follows_the_order, TRAINING, SEED, _maps())
    assert movementexam.sit(_follows_the_order, TRAINING, SEED, _maps()) == first
    assert np.isfinite(first["speed_held"])


def test_episodes_that_never_arrive_are_left_out_of_the_time_ratio_and_counted_in_the_reach_rate() -> None:
    config = movementexam.exam_config(replace(TRAINING, batch=64), _maps(), 64)
    # No episode starts at its goal, so a bot that stands still never arrives and has no time to compare.
    still = movementexam.scores(movementexam.play(_stands_still, config, SEED))
    assert still["ordered_reach_rate"] == 0.0
    assert "time_ratio" not in still
    episodes = movementexam.play(_half_stand_still, config, SEED)
    arrived = [e for e in episodes if e["reached"]]
    missed = [e for e in episodes if not e["reached"]]
    assert len(missed) >= len(episodes) / 2  # the whole episode is the time of each miss
    assert arrived
    scores = movementexam.scores(episodes)
    assert scores["ordered_reach_rate"] == round(len(arrived) / len(episodes), 4)
    expected = sum(e["time"] / e["ideal_seconds"] for e in arrived) / len(arrived)
    assert scores["time_ratio"] == round(expected, 4)


def test_an_order_that_names_no_speed_is_still_graded_on_its_stance_which_the_motor_holds() -> None:
    def no_speed_crouched(state: level0env.Level0State) -> level0env.Level0State:
        order = state.order
        return state._replace(
            order=order._replace(speed=jnp.full_like(order.speed, jnp.nan), crouch=jnp.ones_like(order.crouch))
        )

    config = movementexam.exam_config(replace(TRAINING, batch=32), _maps(), 32)
    episodes = movementexam.play(_ignores_the_order, config, SEED, no_speed_crouched)
    scores = movementexam.scores(episodes)
    # The policy stands, and the order asks for a crouch run: the motor crouches the bot, so its stance is held.
    assert scores["stance_held_crouch_run"] >= 0.9
    # Some orders are for prone. Whatever the stance, only the steps in which the bot changes into it are missed.
    assert max(e["order_steps"] - e["stance_steps"] for e in episodes) <= 3
    assert scores["episodes"] == 32.0


def test_the_goal_lies_at_the_ordered_pace_along_the_route() -> None:
    seen: list[level0env.Level0State] = []

    def note(state: level0env.Level0State) -> level0env.Level0State:
        seen.append(state)
        return state

    config = movementexam.exam_config(replace(TRAINING, batch=32), _maps(), 32)
    episodes = movementexam.play(_follows_the_order, config, SEED, note)
    state = seen[0]
    gait = np.asarray(level0order.ordered_speed(state.order))
    assert gait.min() < RUN_SPEED  # the draw has slow orders
    steps = np.asarray(state.steps)
    for i, episode in enumerate(episodes):
        # The route the episode's seconds cover at the ordered gait, at the goal's share of the episode.
        expected = float(gait[i] * steps[i] * config.dt * level0env.GOAL_FRACTION)
        assert episode["goal_distance"] == pytest.approx(expected, rel=1e-4)
        point = level0env._route_point(state.route[i], state.route_arc[i], jnp.float32(expected))
        np.testing.assert_allclose(np.asarray(state.goal[i]), np.asarray(point), atol=1e-2)
