"""Level 1 with armour classes: each bot wears one, reads it as an input, sees an enemy's class only once it has
seen that enemy, and the class scales the damage the bot takes. A combat training config needs the kit blocks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim import fingerprint
from mapgen.sim.armour import group_factor
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.kitreport import KIT_REPORT_WIDTH, kit_stats
from mapgen.sim.level0loadout import ARMOUR_CLASSES, ARMOUR_ITEMS
from mapgen.sim.level1env import LEARNER_TEAM, Level1Config, Level1Env, Level1EnvError
from mapgen.sim.level1run import settings_of
from mapgen.sim.trainer import TrainerError
from tests.sim.test_level1_combat import _forget, _look
from tests.sim.test_level1env import _region_map, _tables

FACTORS = [group_factor(item, "chest") for item in ARMOUR_ITEMS]

pytestmark = pytest.mark.xdist_group("heavy-sim-files")


def _env(seed: int = 5, **kw: Any) -> Level1Env:
    config = Level1Config(
        stage=LEVEL1[1].stage, learners=4, opponents_count=2, rounds=3, episode_seconds=20.0, armour_classes=True, **kw
    )
    return Level1Env(_region_map(), config, seed, explosive_tables=_tables())


def _worn(env: Level1Env) -> np.ndarray:
    assert env.armour_class is not None
    return env.armour_class


def test_a_combat_config_without_the_kit_blocks_is_refused_and_names_the_switch() -> None:
    with pytest.raises(TrainerError, match="kit_stats"):
        settings_of({"combat": True})
    with pytest.raises(TrainerError, match="kit_stats"):
        settings_of({})


def test_a_combat_config_with_the_kit_blocks_loads() -> None:
    environment, _ = settings_of({"combat": True, "kit_stats": True})
    assert environment.kit_stats


def test_a_config_without_combat_needs_no_kit_blocks() -> None:
    environment, _ = settings_of({"combat": False})
    assert not environment.kit_stats


def test_armour_classes_need_combat() -> None:
    with pytest.raises(Level1EnvError, match="armour"):
        Level1Config(stage=LEVEL1[1].stage, combat=False, armour_classes=True)


def test_each_learner_reads_the_one_hot_of_the_class_it_wears() -> None:
    env = _env()
    obs = env.observation()
    own = np.asarray(obs.own_armour)
    assert own.shape == (3, 4, len(ARMOUR_CLASSES))
    assert (own.sum(axis=-1) == 1).all()
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    worn = _worn(env)[:, learners]
    assert np.array_equal(own.argmax(axis=-1), worn)
    assert len(set(worn.ravel().tolist())) > 1  # the draw gives more than one class


def test_the_armour_draw_follows_the_seed() -> None:
    assert np.array_equal(_worn(_env(7)), _worn(_env(7)))
    assert not np.array_equal(_worn(_env(7)), _worn(_env(8)))


def test_an_enemy_class_is_read_only_by_the_learner_that_saw_that_enemy() -> None:
    env = _env(armour_misread=0.0)  # a glance is sometimes wrong, which other tests check
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    assert (np.asarray(env.observation().enemy_armour) == 0).all()
    env.play(None, seconds=2.0)
    _forget(env)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick - 5, arrived=True)
    obs = env.observation()
    seen = np.asarray(obs.enemy_armour)
    known = np.asarray(obs.enemy_known)
    seen_slot = int(np.flatnonzero(known[0, 0])[0])
    one_hot = np.eye(len(ARMOUR_CLASSES))[_worn(env)[:, enemy]]
    assert np.array_equal(seen[:, 0, seen_slot], one_hot)
    told_slot = int(np.flatnonzero(known[0, 1])[0])
    assert (seen[:, 1, told_slot] == 0).all()  # a callout gives a place, not a class
    assert (np.delete(seen[:, 0], seen_slot, axis=1) == 0).all()


def test_a_heavier_class_takes_less_damage() -> None:
    def lost(armour: int) -> float:
        env = _env(opponents="shooting")
        _worn(env)[:] = armour
        engagement = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
        # Only the learners' class changes: armour on both sides would slow the opponents' deaths too, and a longer
        # fight can cost the learners more health in all.
        factors = np.full(np.shape(engagement["armour_groups"]), FACTORS[0], np.float32)
        factors[..., env.batch.team == LEARNER_TEAM, :] = FACTORS[armour]
        engagement["armour_groups"] = factors
        env.play(None, seconds=6.0)
        health = np.asarray(env.batch.state["health"])[:, env.batch.team == LEARNER_TEAM]
        return float((100.0 - health).sum())

    assert FACTORS[2] < FACTORS[0]
    assert lost(2) < lost(0)


def test_a_kit_report_names_the_class_each_bot_wears_in_each_round() -> None:
    worn = np.asarray([[0, 1], [2, 0], [1, 1]])
    stats = kit_stats(np.zeros((3, 2, len(EXPLOSIVE_KINDS))), [0, 0], worn)
    at = KIT_REPORT_WIDTH - len(ARMOUR_CLASSES)
    assert np.array_equal(stats[..., at:].argmax(axis=-1), worn)
    assert (stats[..., at:].sum(axis=-1) == 1).all()


def test_the_fingerprint_records_the_armour_switch() -> None:
    plain = fingerprint.level1_fingerprint(Level1Config(stage=LEVEL1[1].stage), None)
    worn = fingerprint.level1_fingerprint(Level1Config(stage=LEVEL1[1].stage, armour_classes=True), None)
    assert "armour_classes" not in plain["layout"]["observation"]
    assert worn["layout"]["observation"]["armour_classes"] is True
