"""What a level-1 bot reads off an enemy's model is wrong as often as at level 0, and is drawn once a sighting."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import weapon_stats
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.enemyevents import TRACKER_STREAM
from mapgen.sim.kits import attacker_weapons
from mapgen.sim.level0loadout import glance
from mapgen.sim.level1env import LEARNER_TEAM, Level1Config, Level1Env, Level1EnvError, sample_episode
from mapgen.sim.level1glances import GLANCE_STREAM, EnemyGlances, other_guns
from tests.sim.test_level1_combat import _forget, _look
from tests.sim.test_level1env import _region_map, _tables

ROUNDS = 4000
WEAPONS = attacker_weapons(2)
WORN = np.full((ROUNDS, 2), 2)
PLAYERS, ENEMIES = np.array([0]), np.ones((ROUNDS, 1, 1), int)
SEES = np.zeros((ROUNDS, 2, 2), bool)
SEES[:, 0, 1] = True
HELD = np.tile(np.arange(2), (ROUNDS, 1))


def _at(distance: float) -> np.ndarray:
    return np.broadcast_to(np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]), (ROUNDS, 2, 3))


def _glances(armour: float = 0.5, weapon: float = 0.5) -> EnemyGlances:
    return EnemyGlances(ROUNDS, 2, WEAPONS, 3, armour=armour, weapon=weapon)


def _armour(glances: EnemyGlances) -> np.ndarray:
    return glances.armour(WORN, PLAYERS, ENEMIES)[:, 0, 0]


def _kits(glances: EnemyGlances) -> np.ndarray:
    return glances.guns(_true_kits(), PLAYERS, ENEMIES)[:, 0, 0]


def _true_kits() -> np.ndarray:
    return np.full((2, len(weapon_stats.LAYOUT)), 7.0, np.float32)  # unlike any block of the table


@pytest.mark.parametrize("distance", [200.0, 1150.0, 2000.0, 4000.0])
def test_one_look_misreads_the_armour_as_often_as_level_0_does(distance: float) -> None:
    glances = _glances()
    glances.watch(1, SEES, _at(distance), HELD)
    keys = jax.random.split(jax.random.key(1), ROUNDS)
    level0 = jax.vmap(lambda k: glance(k, jnp.int32(2), jnp.float32(distance), jnp.bool_(True)))(keys)
    mine, theirs = np.mean(_armour(glances) != 2), np.mean(np.asarray(level0) != 2)
    assert abs(mine - theirs) < 0.04
    if distance == 200.0:
        assert mine == theirs == 0.0


def test_a_wrong_weapon_is_a_kit_of_another_weapon_class() -> None:
    glances = _glances()
    glances.watch(1, SEES, _at(2000.0), HELD)
    read, true = _kits(glances), _true_kits()[1]
    wrong = (read != true).any(axis=-1)
    assert 0.46 < wrong.mean() < 0.54
    blocks, classes = other_guns()
    carried = weapon_stats.load()["weapons"][WEAPONS[1]]["class"]
    others = blocks[classes != carried]
    seen = {row.tobytes() for row in read[wrong]}
    assert seen == {row.tobytes() for row in others}
    assert len(set(classes)) > 2


def test_a_longer_look_changes_nothing_and_a_new_sighting_is_a_new_draw() -> None:
    glances = _glances()
    glances.watch(1, SEES, _at(2000.0), HELD)
    first, kit = _armour(glances), _kits(glances)
    for tick in range(2, 12):
        glances.watch(tick, SEES, _at(100.0), HELD)
    assert np.array_equal(_armour(glances), first)
    assert np.array_equal(_kits(glances), kit)
    glances.watch(12, np.zeros_like(SEES), _at(100.0), HELD)
    assert np.array_equal(_armour(glances), first)  # it remembers what it read
    glances.watch(13, SEES, _at(100.0), HELD)
    assert (_armour(glances) == 2).all()  # from close by, the new look is right
    assert (_kits(glances) == _true_kits()[1]).all()


def test_a_round_reads_the_same_in_a_batch_of_any_size() -> None:
    few, many = EnemyGlances(3, 2, WEAPONS, 3, armour=0.5, weapon=0.5), _glances()
    few.watch(1, SEES[:3], _at(2000.0)[:3], HELD[:3])
    many.watch(1, SEES, _at(2000.0), HELD)
    np.testing.assert_array_equal(few.armour_shift, many.armour_shift[:3])
    np.testing.assert_array_equal(few.weapon_shift, many.weapon_shift[:3])


def test_an_enemy_that_takes_another_gun_in_sight_is_read_again_and_keeps_its_armour_read() -> None:
    glances = _glances()
    glances.watch(1, SEES, _at(2000.0), HELD)
    armour, before = _armour(glances), glances.weapon_shift[:, 0, 1].copy()
    glances.watch(2, SEES, _at(2000.0), np.zeros_like(HELD))
    assert (glances.held[:, 0, 1] == 0).all()
    assert (glances.weapon_shift[:, 0, 1] != before).any()
    assert np.array_equal(_armour(glances), armour)


def _env(**kw: Any) -> Level1Env:
    config = Level1Config(
        stage=LEVEL1[1].stage,
        learners=2,
        opponents_count=1,
        rounds=8,
        episode_seconds=20.0,
        armour_classes=True,
        kit_stats=True,
        **kw,
    )
    # Every bot misreads as often as the configuration says: the habit is a factor on that chance.
    episode = sample_episode(config, 5, 3)
    episode = replace(episode, knobs=tuple(replace(k, misread=1.0) for k in episode.knobs))
    return Level1Env(_region_map(), config, 5, explosive_tables=_tables(), episode=episode)


@pytest.mark.parametrize("most", [0.0, 1.0])
def test_the_observation_holds_what_the_bot_read(most: float) -> None:
    env = _env(armour_misread=most, weapon_misread=most)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.play(None, seconds=0.5)
    _forget(env)
    env._glances.in_sight[:] = False
    far = np.asarray(env.batch.state["positions"]).copy()
    far[:, enemy] = far[:, 0] + np.array([3000.0, 0.0, 0.0])
    env.batch.state["positions"] = far
    _look(env, 0, enemy, (3000.0, 0.0, 0.0), tick=env.batch.tick)
    env._record()
    obs = env.observation()
    assert env.armour_class is not None
    assert env._gun_stats is not None
    slot = int(np.flatnonzero(np.asarray(obs.enemy_known)[0, 0])[0])
    right = np.asarray(obs.enemy_armour)[:, 0, slot].argmax(axis=-1) == env.armour_class[:, enemy]
    kit = np.asarray(obs.enemy_gun)[:, 0, slot, :-1]
    assert (right == (most == 0.0)).all()
    assert ((kit == env._gun_stats[enemy].astype(np.float32)).all(axis=-1) == (most == 0.0)).all()


def test_a_misread_chance_outside_0_to_1_is_refused() -> None:
    with pytest.raises(Level1EnvError, match="misread"):
        _env(armour_misread=1.5)


def test_a_glance_never_draws_the_numbers_of_an_enemy_event() -> None:
    def draws(*parts: int) -> np.ndarray:
        return np.random.default_rng(np.random.SeedSequence(parts)).random(4)

    seed, tick = 3, 5
    # A short seed is filled up with zeros, so a glance has the seed of tick 0 of the tracker with the stream `tick`.
    assert not np.array_equal(draws(seed, GLANCE_STREAM, tick), draws(seed, TRACKER_STREAM, tick, 0))
