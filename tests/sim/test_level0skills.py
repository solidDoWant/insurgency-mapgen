"""The level-0 skills: a bot that does what its order says is paid and scores, one that does not is charged."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, level0io, level0skills
from mapgen.sim.jaxmotor import hit_box_offset, look_at
from mapgen.sim.level0env import LEARNER, Level0Config, Level0State, Observation, StepInfo
from mapgen.sim.level0skills import SKILLS, Skill
from mapgen.sim.trainer import to_intent

BATCH = 64
# The columns of the action that ask to fire.
FIRE = level0io.GAUSSIAN


def _play(skill: Skill, act: Callable[[Observation], Any]) -> tuple[Level0State, StepInfo, np.ndarray, np.ndarray]:
    """The skill's exam episodes with the action columns `act` gives: the starts, every step's info and reward, and
    where the bot stood at the end."""
    config = skill.environment(Level0Config(batch=BATCH, map_seeds=1, falling=True), exam=True)
    tables = level0env.map_tables(config)

    def played(key: Any) -> Any:
        state, obs = level0skills.draw(skill, key, config, tables)

        def step(carry: Any, _: None) -> Any:
            result = level0env.step(carry[0], to_intent(carry[1], act(carry[1])))
            return (result.state, result.observation), (result.info, result.reward)

        start = level0env.with_tables(state, tables)
        (end, _), (info, reward) = jax.lax.scan(step, (start, obs), None, length=config.steps)
        return state, info, reward, end.motors.position[:, LEARNER]

    state, info, reward, end = jax.jit(played)(jax.random.key(4))
    return state, info, np.asarray(reward), np.asarray(end)


def _looking(obs: Observation, point: Any, *, fire: bool) -> Any:
    """The action of a bot that turns onto `point`, fires (when `fire`) with its view on it, and also asks to walk."""
    yaw, pitch = jax.vmap(look_at)(obs.position, point)
    off = jnp.stack([(yaw - obs.yaw + 180.0) % 360.0 - 180.0, pitch - obs.pitch], axis=-1)
    on_target = hit_box_offset(off[:, 0], off[:, 1], jnp.linalg.norm(point - obs.position, axis=-1)) <= 1.0
    action = jnp.zeros((BATCH, level0io.ACTION), jnp.float32)
    action = action.at[:, : level0io.MOVE].set(1.0)
    action = action.at[:, level0io.MOVE : level0io.GAUSSIAN].set(off / level0io.VIEW_SCALE)
    return action.at[:, FIRE].set((on_target & fire).astype(jnp.float32))


def test_a_bot_that_turns_onto_the_ordered_point_is_paid_once_and_stays_where_it_is() -> None:
    skill = SKILLS["turn"]
    state, info, reward, end = _play(skill, lambda obs: _looking(obs, obs.order.aim_point, fire=False))
    arrived = np.asarray(skill.measure(info)) > 0
    assert arrived.mean() > 0.95
    paid = reward[:, arrived]
    # The pay comes on one step; every other step costs its share of the time or nothing.
    assert ((paid > 0.0).sum(axis=0) == 1).all()
    assert paid.sum(axis=0).min() > skill.rewards["on_point"] - skill.rewards["time"] - 1e-3
    np.testing.assert_allclose(end[:, :2], np.asarray(state.motors.position)[:, LEARNER, :2], atol=1e-3)


def test_the_points_of_a_turn_lie_all_around_the_view_and_an_exam_has_no_easy_one() -> None:
    state, _, reward, _ = _play(SKILLS["turn"], lambda _: jnp.zeros((BATCH, level0io.ACTION), jnp.float32))
    yaw, _ = jax.vmap(look_at)(state.motors.position[:, LEARNER], state.order.aim_point)
    off = np.asarray((yaw - state.motors.yaw[:, LEARNER] + 180.0) % 360.0 - 180.0)
    assert np.histogram(off, bins=4, range=(-180.0, 180.0))[0].min() >= BATCH // 10
    assert not np.asarray(state.easy).any()
    # A bot that does nothing pays its time and gets nothing.
    assert np.median(reward.sum(axis=0)) < 0.0


def test_fire_on_a_static_target_pays_the_health_and_the_first_round_against_the_order_costs_once() -> None:
    skill = SKILLS["static-fire"]
    state, info, reward, end = _play(skill, lambda obs: _looking(obs, obs.target_seen, fire=True))
    hold = ~np.asarray(state.order.fire)
    assert 0.1 < hold.mean() < 0.45
    removed = np.asarray(skill.measure(info))
    # The aim error of a target is a human's and is drawn once, so many bots miss it with every round.
    assert removed[~hold].mean() > 0.2
    # An order to reload holds the fire for a moment, so only the orders to fire from start to end are compared.
    fires = np.asarray(info.order_fire).all(axis=0)
    assert fires.sum() > BATCH // 2
    np.testing.assert_allclose(reward.sum(axis=0)[fires], removed[fires], atol=1e-4)
    fired = np.asarray(info.fired).sum(axis=0) > 0
    assert fired[hold].mean() > 0.9
    np.testing.assert_allclose(reward.sum(axis=0)[hold & fired], -skill.rewards["against_order"], atol=1e-6)
    np.testing.assert_allclose(end[:, :2], np.asarray(state.motors.position)[:, LEARNER, :2], atol=1e-3)


def test_an_easy_walk_has_half_the_way() -> None:
    config = SKILLS["walk"].environment(Level0Config(batch=BATCH, map_seeds=1, falling=True))
    state = level0skills.draw(SKILLS["walk"], jax.random.key(4), config, level0env.map_tables(config))[0]
    easy = np.asarray(state.easy)
    seconds = np.asarray(level0env.goal_distance(state) / level0env.ordered_pace(state))
    assert seconds[easy].max() == pytest.approx(0.5 * seconds[~easy].min())


def test_an_order_to_crouch_stands_the_bot_up_for_the_next_ladder() -> None:
    config = SKILLS["ladders"].environment(Level0Config(batch=BATCH, map_seeds=1, falling=True))
    tables = level0env.map_tables(config)
    state = level0skills.draw(SKILLS["ladders"], jax.random.key(4), config, tables)[0]
    state = level0env.with_tables(state, tables)
    ladder = np.asarray(level0env.map_episodes(level0env._next_link, state))[:, 0] > 0
    told = np.asarray(state.order.crouch)
    now = np.asarray(level0env.map_episodes(lambda episode: level0env.resolved_order(episode)[0].crouch, state))
    assert (told & ladder).any()
    np.testing.assert_array_equal(now, told & ~ladder)
