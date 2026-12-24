"""A player with the eyes under water cannot fire, and drowns when its air is gone."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import drowning, level0env
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.level1learned import flat_input
from tests.sim.jax_support import ATTACK, corridor_map
from tests.sim.support import new_batch
from tests.sim.test_fire_rows import _env
from tests.sim.test_hullfall import _ledge_yard
from tests.sim.test_rounds_in_a_step import CONFIG, _play, _started

# The hits that the game gave a player held under water for 22 s (seconds since the eyes went under, health): the first
# after 12.0 s, then one every 65 engine ticks.
MEASURED = [(12.0 + 65.0 / 64.0 * i, health) for i, health in enumerate([3, 4, 5, 5, 5, 5, 5, 5, 5, 5])]


def _pool(over: float) -> tuple[Any, ...]:
    """Water `over` units deep over the ground at height 0, everywhere."""
    return (((-9000.0, -9000.0, -50.0), (9000.0, 9000.0, over)),)


def _expected(seconds: float) -> float:
    return float(sum(health for at, health in MEASURED if at <= seconds + 1e-6))


def test_the_health_lost_is_that_of_the_player_held_under_water_in_the_game() -> None:
    for at, _ in MEASURED:
        assert float(drowning.taken(np, at + 0.01)) == _expected(at + 0.01)
        assert float(drowning.taken(np, at - 0.01)) == _expected(at - 0.01)
    assert float(drowning.taken(np, 22.0)) == 47.0


def _batch(over: float) -> Any:
    sim = replace(corridor_map(), water=_pool(over))
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(ATTACK, ((6,),))]
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=60.0, ends_on_arrival=False)
    batch.state["crouched"] = jnp.asarray([[False, True]])
    return batch


def _healths(batch: Any, ticks: int) -> np.ndarray[Any, Any]:
    out = []
    for _ in range(ticks):
        batch.step()
        out.append(np.asarray(batch.state["health"])[0].copy())
    return np.array(out)


def test_only_a_player_with_the_eyes_under_water_drowns_and_it_dies_after_32_seconds() -> None:
    batch = _batch((CROUCH_EYE_HEIGHT + STAND_EYE_HEIGHT) / 2.0)
    health = _healths(batch, 330)
    seconds = np.arange(1, 331) * TICK
    assert (health[:, 0] == 100.0).all(), "its eyes are above the water"
    for t, left in zip(seconds[:215], health[:215, 1], strict=True):
        assert left == pytest.approx(100.0 - _expected(float(t))), t
    died = float(seconds[int(np.argmax(health[:, 1] <= 0.0))])
    assert died == pytest.approx(12.0 + 20 * 65.0 / 64.0, abs=TICK)
    assert not np.asarray(batch.state["alive"])[0, 1]


def test_coming_up_gives_the_air_back_and_no_health() -> None:
    batch = _batch(CROUCH_EYE_HEIGHT + 5.0)
    down = _healths(batch, 135)[-1, 1]
    assert down == 100.0 - 3.0 - 4.0
    batch.state["crouched"] = jnp.asarray([[False, False]])
    up = _healths(batch, 10)[:, 1]
    assert (up == down).all()
    batch.state["crouched"] = jnp.asarray([[False, True]])
    again = _healths(batch, 125)[:, 1]
    assert (again[:119] == down).all()
    assert again[-1] == down - 3.0


def _level0(over: float, steps: int) -> tuple[np.ndarray[Any, Any], ...]:
    """The health that a standing learner of level 0 has lost, and its health input, after each step in water."""
    config = replace(
        level0env.Level0Config(batch=2, episode_seconds=60.0, falling=True),
        region_sources={"ledge_coop": _ledge_yard(top=0.0)},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    wet = jnp.asarray(_pool(over), jnp.float32)[None]
    state = state._replace(water=jnp.tile(wet, (len(state.water), 1, 1, 1)))
    stepper = jax.jit(level0env.step)
    lost, health = [], []
    action = level0env.scripted_policy(obs, jax.random.key(0))
    action = action._replace(has_move_point=jnp.zeros(2, jnp.bool_), crouch=jnp.zeros(2, jnp.bool_))
    for _ in range(steps):
        result = stepper(state, action)
        state = result.state
        lost.append(np.asarray(state.fall_lost)[0, 0])
        health.append(float(np.asarray(result.observation.health)[0]))
    return np.array(lost), np.array(health)


def test_level_0_drowns_its_learner_by_the_same_rule_and_shows_it_in_the_health() -> None:
    lost, health = _level0(300.0, 150)
    assert lost == pytest.approx([_expected((k + 1) * TICK) for k in range(150)])
    assert (health[:119] == 1.0).all()
    assert (health[119:] == 0.5).all(), "its health input says only that it is hurt"
    assert _level0(10.0, 125)[0][-1] == 0.0


def test_a_learner_knows_how_much_air_it_has_used_and_its_time_in_the_enemys_spawn_area() -> None:
    env = _env()
    dry = np.asarray(flat_input(env.observation()))
    assert (np.asarray(env.observation().own_air_used) == 0.0).all()
    assert (np.asarray(env.observation().own_restricted) == 0.0).all()
    under = np.array(env.batch.state["under_water"])
    under[:, int(env._players[0])] = 6.0
    env.batch.state["under_water"] = under
    obs = env.observation()
    assert np.asarray(obs.own_air_used)[:, 0] == pytest.approx([0.5, 0.5])
    assert (np.asarray(flat_input(obs)) != dry).sum() == 2, "one column changes, in each of the two rounds"
    share = np.zeros(env.batch.alive.shape, np.float32)
    share[:, int(env._players[0])] = 0.5
    env.batch.state["restricted"] = share
    held = env.observation()
    assert np.asarray(held.own_restricted)[:, 0] == pytest.approx([0.5, 0.5])
    assert (np.asarray(flat_input(held)) != np.asarray(flat_input(obs))).sum() == 2, "and one other column"
    assert _env(rows=False).observation().own_air_used is None


def test_neither_bot_of_level_0_fires_with_the_eyes_under_water() -> None:
    """The learner and its target hold the trigger at each other: rounds leave both guns on land and none in deep
    water."""
    state, obs = _started(CONFIG)
    dry = _play(state, obs)
    assert dry["fired"].sum() > 50
    assert dry["target_fired"].sum() > 50
    deep = jnp.asarray((((-9000.0, -9000.0, -5000.0), (9000.0, 9000.0, 5000.0)),), jnp.float32)
    water = jnp.broadcast_to(deep, (len(state.water), *deep.shape))
    wet = _play(state._replace(water=water, under_water=jnp.full_like(state.under_water, TICK)), obs)
    assert (int(wet["fired"].sum()), int(wet["target_fired"].sum())) == (0, 0), "learner, target"
