"""The commander's network reads what the commander sees: every field but the host's, and the reported enemy places."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.level2env import LEVEL2_STAGES, CommanderObs, Level2Env
from mapgen.sim.level2policy import HOST_FIELDS, Masks, Net, features, masks_of
from mapgen.sim.soundreport import SOUND_KINDS
from tests.sim.test_level2_sightings import CONFIG, SEED, _sim

FIELDS = tuple(name for name in CommanderObs._fields if name not in HOST_FIELDS)


@functools.cache
def _env() -> Level2Env:
    return Level2Env(_sim(), replace(CONFIG, kit_stats=True), SEED)


@functools.cache
def _obs() -> CommanderObs:
    """An observation of the environment with one reported enemy, in the first slot."""
    obs = _env().observation()
    assert obs.known_enemy is not None
    slot = jnp.arange(obs.known_enemy.shape[1]) == 0
    return obs._replace(
        # The bots stand apart, so the reporter of an enemy makes a difference.
        position=obs.position + 100.0 * jnp.arange(obs.position.shape[1])[None, :, None],
        known_enemy=slot[None],
        known_enemy_position=jnp.where(slot[None, :, None], 500.0, 0.0),
        known_enemy_age=jnp.where(slot[None], 3.0, 0.0),
        sound_place=jnp.where(slot[None, :, None], 800.0, 0.0),
        sound_amount=jnp.where(slot[None, :, None], 2.0, 0.0) * jnp.ones(len(SOUND_KINDS)),
    )


def _inputs(obs: CommanderObs) -> np.ndarray[Any, Any]:
    return np.concatenate([np.asarray(part).ravel() for part in features(obs, 100.0)])


@pytest.mark.parametrize("name", FIELDS)
def test_a_change_of_each_field_changes_the_network_input(name: str) -> None:
    obs = _obs()
    value = getattr(obs, name)
    assert value is not None
    if name == "area":
        changed = jnp.where(value >= 0, -1, 1)
    elif value.dtype == bool:
        changed = ~value
    else:
        changed = value + 1
    assert (_inputs(obs._replace(**{name: changed})) != _inputs(obs)).any()


@functools.cache
def _net() -> tuple[Net, Any, Masks]:
    net, obs = Net(width=16, heads=2), _obs()
    masks = masks_of(_env().tables, obs.stage)
    return net, net.init(jax.random.key(0), features(obs, 100.0), obs.alive, masks), masks


def _value(obs: CommanderObs) -> np.ndarray[Any, Any]:
    net, params, masks = _net()
    return np.asarray(net.apply(params, features(obs, 100.0), obs.alive, masks)[1])


def test_the_network_answers_to_a_reported_enemy_place_and_not_to_an_empty_slot() -> None:
    obs = _obs()
    moved = obs._replace(known_enemy_position=obs.known_enemy_position.at[0, 0].add(1000.0))
    assert not np.allclose(_value(moved), _value(obs), atol=1e-6)
    empty = obs._replace(known_enemy_position=obs.known_enemy_position.at[0, 1].add(1000.0))
    np.testing.assert_array_equal(_value(empty), _value(obs))


def test_the_network_answers_to_a_place_with_fire_and_not_to_an_empty_slot() -> None:
    obs = _obs()
    moved = obs._replace(sound_place=obs.sound_place.at[0, 0].add(1000.0))
    assert not np.allclose(_value(moved), _value(obs), atol=1e-6)
    empty = obs._replace(sound_place=obs.sound_place.at[0, 1].add(1000.0))
    np.testing.assert_array_equal(_value(empty), _value(obs))


def test_an_enemy_that_nobody_reported_changes_no_input() -> None:
    env = _env()
    before = _inputs(env.observation())
    places = np.asarray(env.batch.state["positions"]).copy()
    foes = np.flatnonzero(env.batch.team != env.attack_team)
    env.batch.state["positions"] = places + 700.0 * np.isin(np.arange(places.shape[1]), foes)[None, :, None]
    after = _inputs(env.observation())
    env.batch.state["positions"] = places
    np.testing.assert_array_equal(after, before)


def test_the_stage_clock_starts_at_the_tick_the_stage_changes() -> None:
    sim, config = _sim(), replace(CONFIG, stage=LEVEL2_STAGES[2])
    env = Level2Env(replace(sim, stages=(sim.stages[0], replace(sim.stages[0], index=1))), config, SEED)
    for _ in range(3):
        env.tick()
    # The rules keep the stage: the next tick shows it.
    own = next(h for h in env.batch.hook_state if "stage_done" in h)
    own["stage"] = np.asarray(own["stage"]) + 1
    env.tick()
    assert (np.asarray(env.batch.state["stage"]) == 1).all()
    began = env.time
    for _ in range(5):
        env.tick()
    # The commander looks for the first time since the change.
    assert float(env.observation().stage_time[0]) == pytest.approx(env.time - began, abs=1e-4)
