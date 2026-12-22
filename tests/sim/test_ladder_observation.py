from __future__ import annotations

import jax
import numpy as np

from mapgen.sim import level0env, trainer
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map


def _config(map_name: str, size: int, **extra: object) -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        ladder_training=True,
        fixed_maps=(micro_map(map_name, size, 0),),
        goal_ranges=True,
        with_target=False,
        **extra,  # type: ignore[arg-type]
    )


def test_the_observation_names_a_ladder_as_the_next_link() -> None:
    config = _config("ladder", 2, terrain_shares={"ladder": 1.0})
    state, obs = level0env.reset(jax.random.key(0), config)
    assert np.asarray(obs.next_link).shape == (config.batch, 4)
    # The waypoint of the first step is the start's own area; the walk then heads for the next area.
    link = np.zeros((config.batch, 4), np.float32)
    for k in jax.random.split(jax.random.key(1), 6):
        result = level0env.step(state, level0env.walking_policy(obs, k))
        state, obs = result.state, result.observation
        now = np.asarray(obs.next_link)
        link = np.where(now[:, :1] == 1.0, now, link)
    on_ladder = link[:, 0] == 1.0
    assert on_ladder.any()
    assert np.allclose(np.linalg.norm(link[on_ladder, 1:3], axis=-1), 1.0, atol=1e-4)
    assert set(link[on_ladder, 3]) <= {-1.0, 1.0}


def test_the_observation_has_no_ladder_next_link_on_a_flat_map() -> None:
    _, obs = level0env.reset(jax.random.key(0), _config("corridor", 8))
    assert (np.asarray(obs.next_link) == 0.0).all()


def test_the_network_input_gains_the_ladder_inputs_only_with_ladder_training() -> None:
    _, obs = level0env.reset(jax.random.key(0), _config("ladder", 2))
    plain = obs._replace(next_link=None)
    width = trainer.features(obs).shape[-1]
    assert width == trainer.features(plain).shape[-1] + trainer.NEXT_LINK_FEATURES
    assert trainer.feature_count(ladders=True) - trainer.feature_count() == trainer.NEXT_LINK_FEATURES
    assert trainer.feature_count(ladders=False) == trainer.feature_count()
