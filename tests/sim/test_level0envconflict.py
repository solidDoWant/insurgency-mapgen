"""The conflict rows applied to level 0's order inside its environment: what the observation holds each step."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0order
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, Level0State, Observation
from mapgen.sim.level0orderinput import _blank
from mapgen.sim.limits import MAX_SPEED

CONFIG = Level0Config(batch=4, episode_seconds=1.0, map_seeds=2, orders=True, guns="full")


def _with_order(state: Level0State, **fields: Any) -> Level0State:
    """`state` with every episode ordered the blank order plus `fields`."""
    one = _blank(jnp.zeros(3, jnp.float32), None)._replace(**fields)
    batch = state.time.shape[0]
    order = jax.tree.map(lambda leaf: jnp.stack([jnp.asarray(leaf)] * batch), one)
    return state._replace(order=order)


def _observe(state: Level0State) -> Observation:
    obs: Observation = level0env.map_episodes(lambda one: level0env._observe(one, False), state)
    return obs


def _after_a_step(state: Level0State) -> Observation:
    return level0env.step(state, idle_intents(state.time.shape[0])).observation


def _reset() -> Level0State:
    return level0env.reset(jax.random.key(3), CONFIG)[0]


def test_an_order_with_no_conflict_is_kept_and_marks_no_row() -> None:
    obs = _after_a_step(_with_order(_reset(), has_move_point=jnp.bool_(True)))
    assert np.asarray(obs.conflict_flag).tolist() == [level0order.KEPT] * 4
    assert np.asarray(obs.conflict_rows)[:, 0].all()
    assert np.asarray(obs.conflict_rows)[:, 1:].sum() == 0
    assert np.asarray(obs.order.has_move_point).all()


def test_sprint_with_fire_drops_the_fire_before_the_net_sees_it() -> None:
    obs = _after_a_step(_with_order(_reset(), fire=jnp.bool_(True), speed=jnp.float32(MAX_SPEED)))
    assert np.asarray(obs.conflict_flag).tolist() == [level0order.DROPPED] * 4
    assert not np.asarray(obs.order.fire).any()
    rows = np.asarray(obs.conflict_rows)
    assert rows[:, 16].all()
    assert rows.sum() == 4


def test_fire_with_reload_changes_the_order_and_names_the_row() -> None:
    obs = _after_a_step(_with_order(_reset(), fire=jnp.bool_(True), reload=jnp.bool_(True)))
    assert np.asarray(obs.conflict_flag).tolist() == [level0order.CHANGED] * 4
    assert np.asarray(obs.conflict_rows)[:, 3].all()
    # One of the two is thrown away, whichever the gun's loading calls for.
    assert (np.asarray(obs.order.fire) ^ np.asarray(obs.order.reload)).all()


def test_a_reload_under_way_stays_in_the_order_the_net_sees() -> None:
    state = _reset()
    gun = dict(state.gun)
    gun["kind"] = gun["kind"].at[:, 0].set(1)
    state = _with_order(state._replace(gun=gun))
    seen = _observe(state)
    assert np.asarray(seen.order.reload).all()
    assert np.asarray(seen.conflict_flag).tolist() == [level0order.CHANGED] * 4
    assert np.asarray(seen.conflict_rows)[:, 29].all()


def test_without_orders_the_observation_has_no_order_or_conflict_fields() -> None:
    state, obs = level0env.reset(jax.random.key(3), replace(CONFIG, orders=False))
    stepped = level0env.step(state, idle_intents(CONFIG.batch)).observation
    for seen in (obs, stepped):
        assert seen.order is None
        assert seen.conflict_flag is None
        assert seen.conflict_rows is None
