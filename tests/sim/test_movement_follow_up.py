"""Movement episodes with a follow-up order: a second order on the same route, given on arrival at a nearer first
goal or at a drawn time before it. Only the last goal ends the episode, and each leg is graded from its own order."""

from __future__ import annotations

import functools
import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, movementexam
from mapgen.sim.level0env import FOLLOW_MID_ROUTE, FOLLOW_NONE, FOLLOW_ON_ARRIVAL, Level0Config
from mapgen.sim.level0order import ORDER_LATENCY
from tests.sim.test_movement_route_orders import _config, _straight_to_the_order


def _followed(share: float = 1.0) -> Level0Config:
    return replace(_config(), follow_up_share=share)


@functools.cache
def _play(share: float, seed: int) -> dict[str, np.ndarray]:
    """Plays the exam's episodes of `seed` step by step with the bot that walks to its order, and returns per
    episode the drawn follow-up, the time it was given (NaN: never), the time the last goal was reached (NaN:
    never), the step the episode first ended, the goal paid at the first arrival and the ideal seconds of each leg."""
    config = _followed(share)
    k_reset, k_policy = jax.random.split(jax.random.key(seed))
    state, obs = level0env.reset(k_reset, config)
    batch = config.batch
    kind = np.asarray(state.follow_up).copy()
    first_goal = np.asarray(state.goal).copy()
    last_goal = np.asarray(state.follow_goal).copy()
    given = np.full(batch, np.nan)
    arrived = np.full(batch, np.nan)
    ended = np.full(batch, -1)
    first_ideal = np.asarray(level0env.ideal_seconds(state)).copy()
    second_ideal = np.full(batch, np.nan)
    leg_left = np.full(batch, np.nan)
    pending = kind != FOLLOW_NONE
    for index, k in enumerate(jax.random.split(k_policy, config.steps)):
        result = level0env.step(state, _straight_to_the_order(obs, k))
        state, obs = result.state, result.observation
        now = float(np.asarray(state.time)[0])
        follow = np.asarray(state.follow_up)
        new = pending & (follow == FOLLOW_NONE)
        given[new] = now
        second_ideal[new] = np.asarray(level0env.ideal_seconds(state))[new]
        leg_left[new] = np.asarray(state.leg_distance)[new]
        pending &= ~new
        done = np.asarray(result.done) & (ended < 0)
        ended[done] = index
        reached = np.asarray(result.info.reached) & np.isnan(arrived)
        arrived[reached] = now
    return {
        "kind": kind,
        "first_goal": first_goal,
        "last_goal": last_goal,
        "given": given,
        "arrived": arrived,
        "ended": ended,
        "first_ideal": first_ideal,
        "second_ideal": second_ideal,
        "leg_left": leg_left,
        "goal": np.asarray(state.goal),
    }


def test_share_zero_gives_every_episode_one_order_at_the_usual_goal() -> None:
    state, _ = level0env.reset(jax.random.key(3), _followed(0.0))
    assert (np.asarray(state.follow_up) == FOLLOW_NONE).all()
    np.testing.assert_array_equal(np.asarray(state.goal), np.asarray(state.follow_goal))


def test_a_follow_up_moves_the_goal_on_and_only_the_last_goal_ends_the_episode() -> None:
    played = _play(1.0, 0)
    kind = played["kind"]
    # Every episode gets a follow-up at share 1, of both kinds.
    assert set(kind.tolist()) == {FOLLOW_ON_ARRIVAL, FOLLOW_MID_ROUTE}
    assert not np.isnan(played["given"]).any()
    # The episode ends at the follow-up's goal: the goal it holds at the end is the last goal, and it is reached
    # only after the follow-up was given.
    np.testing.assert_array_equal(played["goal"], played["last_goal"])
    arrived = ~np.isnan(played["arrived"])
    assert arrived.sum() >= 24
    assert (played["arrived"][arrived] > played["given"][arrived]).all()
    assert (played["ended"][arrived] >= 0).all()


def test_a_mid_route_follow_up_is_given_within_the_first_legs_ideal_time() -> None:
    played = _play(1.0, 0)
    mid = played["kind"] == FOLLOW_MID_ROUTE
    assert mid.sum() >= 8
    # Given within the first leg's ideal time: a bot that walks at its order's pace has not reached the first goal.
    assert (played["given"][mid] <= played["first_ideal"][mid] + 0.1).all()


def test_each_leg_is_graded_against_the_ideal_time_of_its_own_route() -> None:
    config = _followed()
    played = _play(1.0, 0)
    state, _ = level0env.reset(jax.random.split(jax.random.key(0))[0], config)
    pace = np.asarray(level0env.ordered_pace(state))
    total = np.minimum(np.asarray(level0env.goal_distance(state)), np.asarray(state.route_arc)[:, -1])
    on_arrival = played["kind"] == FOLLOW_ON_ARRIVAL
    # On arrival the follow-up's leg is the route left from the first goal to the last.
    first = np.asarray(state.leg_distance)
    np.testing.assert_allclose(played["leg_left"][on_arrival], (total - first)[on_arrival], rtol=1e-5, atol=1e-3)
    expected = np.maximum(played["leg_left"] - level0env.REACH_RADIUS, pace * config.dt) / pace
    np.testing.assert_allclose(played["second_ideal"], expected, rtol=1e-5)
    # The follow-up's ideal time is that of its own leg: no longer than the whole route's, and shorter for one given
    # at the first goal.
    whole = np.maximum(total - level0env.REACH_RADIUS, pace * config.dt) / pace
    assert (played["second_ideal"] <= whole + 1e-4).all()
    assert (played["second_ideal"][on_arrival] < whole[on_arrival] - 0.1).all()


def test_the_exam_grades_the_last_goal_with_its_time_counted_from_the_follow_up() -> None:
    config = _followed()
    played = _play(1.0, 0)
    episodes = movementexam.play(_straight_to_the_order, config, 0)
    reached = np.array([e["reached"] for e in episodes])
    np.testing.assert_array_equal(reached, ~np.isnan(played["arrived"]))
    times = np.array([e["time"] for e in episodes])
    np.testing.assert_allclose(times[reached], (played["arrived"] - played["given"])[reached], atol=1e-4)
    # The same seed gives the same records, byte for byte.
    again = movementexam.play(_straight_to_the_order, config, 0)
    assert json.dumps(episodes, sort_keys=True) == json.dumps(again, sort_keys=True)


def _first_goal_out_of_reach(state: level0env.Level0State) -> level0env.Level0State:
    """Every episode waits for an on-arrival follow-up at a first goal lifted high above its place on the route: no
    bot comes within reach of it, as a bot that cuts a bend or drops past its first goal does not."""
    batch = state.step.shape[0]
    lifted = state.goal + jnp.array([0.0, 0.0, 4.0 * level0env.VERTICAL_GAP], jnp.float32)
    return state._replace(goal=lifted, follow_up=jnp.full(batch, FOLLOW_ON_ARRIVAL, jnp.int32))


def test_a_bot_that_goes_past_its_first_goal_out_of_reach_gets_the_follow_up_and_can_arrive() -> None:
    config = _followed()
    k_reset, k_policy = jax.random.split(jax.random.key(0))
    state, obs = level0env.reset(k_reset, config)
    state = _first_goal_out_of_reach(state)
    given = np.full(config.batch, np.nan)
    arrived = np.full(config.batch, np.nan)
    for k in jax.random.split(k_policy, config.steps):
        result = level0env.step(state, _straight_to_the_order(obs, k))
        state, obs = result.state, result.observation
        now = float(np.asarray(state.time)[0])
        given[(np.asarray(state.follow_up) == FOLLOW_NONE) & np.isnan(given)] = now
        arrived[np.asarray(result.info.reached) & np.isnan(arrived)] = now
    reached = ~np.isnan(arrived)
    # Going past the first goal along the route gives the follow-up, so the last goal can still be reached.
    assert reached.sum() >= 24
    assert (arrived[reached] > given[reached]).all()
    # The exam agrees, with the time counted from the follow-up.
    episodes = movementexam.play(_straight_to_the_order, config, 0, arrange=_first_goal_out_of_reach)
    np.testing.assert_array_equal(np.array([e["reached"] for e in episodes]), reached)
    times = np.array([e["time"] for e in episodes])
    np.testing.assert_allclose(times[reached], (arrived - given)[reached], atol=1e-4)


def test_a_changed_order_reaches_the_bot_late_by_the_order_latency_on_average() -> None:
    config = replace(_followed(), order_latency=ORDER_LATENCY)
    state, obs = level0env.reset(jax.random.key(4), config)
    late = np.asarray(state.order_late)
    assert 0.35 < late.mean() < 0.9  # 0.0625 s in steps of 0.1 s
    changed = 0
    for key in jax.random.split(jax.random.key(5), 12):
        before = np.asarray(state.order.move_point)
        result = level0env.step(state, _straight_to_the_order(obs, key))
        state, obs = result.state, result.observation
        given, played = np.asarray(state.order.move_point), np.asarray(obs.order.move_point)
        np.testing.assert_array_equal(played, np.where(late[:, None], before, given))
        changed += int((before != given).any(axis=-1)[late].sum())
    assert changed > 0
    prompt, _ = level0env.reset(jax.random.key(4), replace(config, order_latency=0.0))
    assert not np.asarray(prompt.order_late).any()
