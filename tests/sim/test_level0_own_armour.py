"""The learner wears an armour class that scales the target's damage, and the bot reads its own class."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0loadout, theater_values
from mapgen.sim.bullet_damage import HIT_GROUPS, health_lost
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, reset, step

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


def _lost_over_range(item: str | None, group: str) -> np.ndarray:
    """The health a round of the target's gun takes in `group` at each distance up to 3000 units."""
    values = theater_values.load()
    return np.asarray([health_lost(values, CONFIG.weapon, group, float(d), armour=item) for d in range(0, 3000, 25)])


@pytest.fixture(scope="module")
def per_class() -> dict[str, np.ndarray]:
    return {name: _first_hits(CONFIG, np.full(BATCH, i)) for i, name in enumerate(level0loadout.ARMOUR_ITEMS)}


@pytest.mark.parametrize("item", ["ins_light_armor", "ins_heavy_armor"])
def test_a_round_takes_the_health_of_its_hit_group_in_the_armour_worn(
    per_class: dict[str, np.ndarray], item: str
) -> None:
    bare = per_class["none"]
    worn = per_class[item]
    landed = bare > 0
    assert landed.any()
    # The target stands a few hundred units away; the armour factor comes before the cap at full health, so the loss is
    # that of one hit group at one distance and not a share of the capped bare loss.
    pairs = {
        (int(b), int(w))
        for g in HIT_GROUPS
        for b, w in zip(_lost_over_range(None, g), _lost_over_range(item, g), strict=True)
    }
    assert {(round(float(b)), round(float(w))) for b, w in zip(bare[landed], worn[landed], strict=True)} <= pairs
    assert (worn[landed] < bare[landed]).any()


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
