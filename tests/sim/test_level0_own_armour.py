"""The learner wears an armour class that scales the target's damage, and the bot reads its own class."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0loadout, trainer
from mapgen.sim.armour import HIT_GROUPS, group_factor
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, reset, step
from mapgen.sim.trainer import TrainConfig

BATCH = 12
CONFIG = Level0Config(
    batch=BATCH, episode_seconds=6.0, map_seeds=2, guns="full", falling=True, target_fires=True, own_armour=True
)


def _first_hits(config: Level0Config, classes: np.ndarray) -> np.ndarray:
    """The health the first landed round takes from each episode's idle learner, when every episode wears `classes`."""
    state, _ = reset(jax.random.key(3), config)
    state = state._replace(own_armour_class=jnp.asarray(classes, jnp.int32))
    first = np.zeros(config.batch)
    for _ in range(round(config.episode_seconds / config.dt)):
        result = step(state, idle_intents(config.batch))
        state = result.state
        taken = np.asarray(result.info.taken)
        first = np.where((first == 0) & (taken > 0), taken, first)
    return first


@pytest.fixture(scope="module")
def per_class() -> dict[str, np.ndarray]:
    return {name: _first_hits(CONFIG, np.full(BATCH, i)) for i, name in enumerate(level0loadout.ARMOUR_ITEMS)}


@pytest.mark.parametrize("item", ["ins_light_armor", "ins_heavy_armor"])
def test_a_round_takes_the_theater_factor_of_the_armour_worn(per_class: dict[str, np.ndarray], item: str) -> None:
    bare = per_class["none"]
    worn = per_class[item]
    landed = bare > 0
    assert landed.any()
    # The round's hit group varies with the aim error, so each episode's ratio is the factor of one hit group; the
    # head is bare in the stock theater, the chest and stomach are not.
    factors = {group_factor(item, g) for g in HIT_GROUPS}
    ratios = worn[landed] / bare[landed]
    for ratio in ratios:
        assert min(abs(ratio - f) for f in factors) < 1e-3
    assert (ratios < 0.999).any()
    assert group_factor(item, "chest") < 1.0


def test_each_episode_draws_a_class_from_its_key_and_the_input_shows_it() -> None:
    state, obs = reset(jax.random.key(5), CONFIG)
    again, _ = reset(jax.random.key(5), CONFIG)
    classes = np.asarray(state.own_armour_class)
    assert classes.tobytes() == np.asarray(again.own_armour_class).tobytes()
    assert set(classes.tolist()) == set(range(len(level0loadout.ARMOUR_CLASSES)))
    shown = np.asarray(obs.own_armour)
    assert shown.shape == (BATCH, len(level0loadout.ARMOUR_CLASSES))
    assert shown.argmax(axis=-1).tolist() == classes.tolist()
    assert shown.sum(axis=-1).tolist() == [1.0] * BATCH


def test_with_the_switch_off_the_learner_wears_nothing() -> None:
    off = replace(CONFIG, own_armour=False)
    state, obs = reset(jax.random.key(5), off)
    assert state.own_armour_class is None
    assert obs.own_armour is None
    assert _first_hits(off, np.zeros(BATCH)).tolist() == _first_hits(CONFIG, np.zeros(BATCH)).tolist()


def test_the_trainer_input_grows_by_the_class_one_hot() -> None:
    assert trainer.feature_count(own_armour=True) == trainer.feature_count() + len(level0loadout.ARMOUR_CLASSES)
    _, obs = reset(jax.random.key(5), CONFIG)
    assert trainer.features(obs).shape[-1] == trainer.feature_count(health=True, own_armour=True)
    assert not TrainConfig().own_armour
    with pytest.raises(ValueError, match="own_armour"):
        TrainConfig(orders=True, own_armour=True)


def test_a_trainer_environment_and_network_follow_the_switch(tmp_path: Any) -> None:
    config = TrainConfig(stage="aim", guns="aim", falling=True, target_fires=True, own_armour=True)
    assert trainer.Trainer(tmp_path, config)._env(4).own_armour
    off = config.model_copy(update={"own_armour": False})
    assert not trainer.Trainer(tmp_path / "off", off)._env(4).own_armour
    width = {}
    for c in (config, off):
        params = trainer.initial_params(trainer.level0_net(c), c)
        width[c.own_armour] = min(leaf.shape[0] for leaf in jax.tree.leaves(params) if leaf.ndim == 2)
    assert width[True] - width[False] == len(level0loadout.ARMOUR_CLASSES)


def test_own_armour_without_target_fires_is_refused() -> None:
    with pytest.raises(ValueError, match="own_armour needs target_fires"):
        TrainConfig(own_armour=True)
    assert TrainConfig(falling=True, target_fires=True, own_armour=True).own_armour
