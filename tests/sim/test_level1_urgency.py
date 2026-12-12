"""Level 1 sets the urgency of each order, and it reaches level 0."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level1areanet import URGENCY_CHOICES, AreaNet
from mapgen.sim.level1env import URGENCIES, Action, Level1Env, Level1EnvError, no_action, scripted_level0
from mapgen.sim.level1learned import LearnedLevel1Policy, flat_input
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.policy import TeamOrders
from tests.sim.test_level1env import _config, _goto, _region_map, _tables


def _recording_env(seen: list[Any], urgency: bool) -> Level1Env:
    def level0(intents: IntentArrays) -> TeamOrders:
        jax.debug.callback(lambda u: seen.append(None if u is None else np.asarray(u).copy()), intents.urgency)
        return scripted_level0(None, intents)

    return Level1Env(_region_map(), _config(0, urgency=urgency), 3, explosive_tables=_tables(), level0=level0)


def _env(urgency: bool, **kw: Any) -> Level1Env:
    return Level1Env(_region_map(), _config(0, urgency=urgency, **kw), 3, explosive_tables=_tables())


def test_the_urgency_of_an_action_reaches_the_level_0_intents() -> None:
    seen: list[Any] = []
    env = _recording_env(seen, True)
    action = _goto(env, max(a.id for a in env.sim_map.areas))
    chosen = jnp.asarray([[1.0, 0.0][: env.learners]] * env.config.rounds, jnp.float32)
    env.step(action._replace(urgency=chosen))
    assert seen
    assert all(np.array_equal(u, np.asarray(chosen)[0]) for u in seen)


def test_with_the_switch_off_level_0_sees_no_urgency_and_an_urgency_is_refused() -> None:
    seen: list[Any] = []
    env = _recording_env(seen, False)
    assert no_action(env.learners).urgency is None
    env.step(_goto(env, max(a.id for a in env.sim_map.areas)))
    assert seen
    assert all(u is None for u in seen)
    with pytest.raises(Level1EnvError):
        env.set_action(_goto(env, 0)._replace(urgency=jnp.zeros((env.config.rounds, env.learners), jnp.float32)))


def test_the_scripted_policy_sends_half_urgency_for_every_order() -> None:
    env = _env(True)
    env.play(ScriptedLevel1Policy(env), seconds=0.5)
    obs = env.observation()
    action = ScriptedLevel1Policy(env)(obs)
    assert np.asarray(action.urgency).shape == np.asarray(obs.alive).shape
    assert (np.asarray(action.urgency) == 0.5).all()


def test_the_scripted_policy_play_is_the_same_with_the_switch_on() -> None:
    on, off = _env(True), _env(False)
    on.play(ScriptedLevel1Policy(on), seconds=1.0)
    off.play(ScriptedLevel1Policy(off), seconds=1.0)
    assert np.array_equal(np.asarray(on.batch.positions), np.asarray(off.batch.positions))


def test_the_urgency_head_chooses_one_of_three_settings_and_the_switch_off_has_no_head() -> None:
    env = _env(True, area_rows=6)
    env.play(None, seconds=0.5)
    obs = env.observation()
    flat = flat_input(obs)
    net = AreaNet(urgency=True)
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat)
    out: Any = net.apply(params, obs.area_features, obs.area_mask, flat)
    assert out[-1].shape == (*np.asarray(obs.alive).shape, URGENCY_CHOICES)
    assert len(URGENCIES) == URGENCY_CHOICES
    action = LearnedLevel1Policy(params, net)(obs)
    assert set(np.unique(np.asarray(action.urgency)).tolist()) <= set(URGENCIES)
    plain = AreaNet()
    plain_params = plain.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat)
    assert len(plain.apply(plain_params, obs.area_features, obs.area_mask, flat)) == 2


def test_a_fixed_seed_run_with_urgency_gives_the_same_bytes_twice() -> None:
    def run() -> bytes:
        env = _env(True)
        env.play(ScriptedLevel1Policy(env), seconds=1.0)
        return b"".join(np.asarray(x).tobytes() for x in (*env.observation(), env.batch.positions))

    assert run() == run()


def test_an_action_without_urgency_has_four_leaves() -> None:
    assert len(jax.tree.leaves(Action(*no_action(2)))) == 4
    assert len(jax.tree.leaves(no_action(2, urgency=True))) == 5


def _urgency_in_state(env: Level1Env) -> np.ndarray:
    return np.asarray(env.batch.hook_state[0][f"state.2.{Action._fields.index('urgency')}"])


def test_an_urgency_outside_zero_to_one_is_clipped() -> None:
    env = _env(True)
    shape = (env.config.rounds, env.learners)
    wild = np.full(shape, 7.0, np.float32)
    wild[:, 0] = -3.0
    env.set_action(_goto(env, 0)._replace(urgency=jnp.asarray(wild)))
    stored = _urgency_in_state(env)
    assert (stored[:, 0] == 0.0).all()
    assert (stored[:, 1:] == 1.0).all()


def test_an_urgency_in_range_is_kept_as_it_is() -> None:
    env = _env(True)
    chosen = np.full((env.config.rounds, env.learners), 0.25, np.float32)
    env.set_action(_goto(env, 0)._replace(urgency=jnp.asarray(chosen)))
    assert np.array_equal(_urgency_in_state(env), chosen)


def test_a_nan_urgency_is_refused() -> None:
    env = _env(True)
    bad = np.full((env.config.rounds, env.learners), 0.5, np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(Level1EnvError, match="NaN"):
        env.set_action(_goto(env, 0)._replace(urgency=jnp.asarray(bad)))
