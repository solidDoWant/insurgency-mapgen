"""A target in a dark area of a stock map is missed more often at level 0 too, by the rule of the match simulator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.level0exam import exam_config
from mapgen.sim.regions import RegionSource
from mapgen.sim.settings import EXAM_LIGHT, LOW_LIGHT, TRAINING_LOW_LIGHT, Darkness
from mapgen.sim.trainer import TrainConfig, Trainer
from tests.sim.test_hullfall import _ledge_yard

ALWAYS = Darkness(full_light=300.0, miss_dark=1.0)
BATCH = 256


def _source(light: float, first: float = 1e-3) -> RegionSource:
    """The yard lit to `light`, but for its first area. A trace of light there makes a dark yard one with light data."""
    yard = _ledge_yard(top=0.0)
    areas = tuple(replace(a, light=light if i else first) for i, a in enumerate(yard.sim.areas))
    return RegionSource(replace(yard.sim, areas=areas), yard.mesh)


def _config(source: RegionSource, **settings: Any) -> level0env.Level0Config:
    base = level0env.Level0Config(batch=BATCH, region_sources={"ledge_coop": source}, region_count=1, held_out=())
    return replace(base, **settings)


def _start(source: RegionSource, **settings: Any) -> level0env.Level0State:
    return level0env.reset(jax.random.key(2), _config(source, **settings))[0]


def _looks(state: level0env.Level0State) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Whether each episode sees its target now, and whether it would with no darkness."""
    look = jax.jit(lambda s: level0env.map_episodes(level0env._in_sight, s))
    clear = look(state._replace(dark=None, miss_dark=None, look_key=None))
    return np.asarray(look(state)), np.asarray(clear)


@pytest.mark.parametrize(
    ("light", "strength", "share"), [(300.0, 1.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.5, 0.5), (0.0, 0.0, 1.0)]
)
def test_a_target_in_the_dark_is_missed_by_the_strength_of_the_episode(
    light: float, strength: float, share: float
) -> None:
    state = _start(_source(light, first=max(light, 1e-3)), low_light=ALWAYS, low_light_strength=(strength, strength))
    seen, clear = _looks(state)
    assert clear.sum() > 50
    assert not (seen & ~clear).any()
    assert seen[clear].mean() == pytest.approx(share, abs=0.0 if share in {0.0, 1.0} else 0.15)


def test_a_map_without_light_data_plays_as_before() -> None:
    dark, off = (_start(_source(0.0, first=0.0), low_light=low) for low in (ALWAYS, None))
    assert dark.dark is None
    for a, b in zip(jax.tree.leaves(dark), jax.tree.leaves(off), strict=True):
        assert np.array_equal(
            jax.random.key_data(a) if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key) else a,
            jax.random.key_data(b) if jax.dtypes.issubdtype(b.dtype, jax.dtypes.prng_key) else b,
            equal_nan=True,
        )


def test_training_draws_the_strength_of_each_episode_and_every_exam_plays_one(tmp_path: Path) -> None:
    drawn = np.asarray(_start(_source(0.0), low_light=ALWAYS, low_light_strength=TRAINING_LOW_LIGHT).miss_dark)
    assert drawn.min() < 0.05
    assert 0.95 < drawn.max() <= 1.0
    trainer = Trainer(tmp_path, TrainConfig())
    assert trainer.env.low_light == LOW_LIGHT
    assert trainer.env.low_light_strength == TRAINING_LOW_LIGHT
    assert trainer._split_env(holdout=False).low_light_strength == EXAM_LIGHT
    assert exam_config(trainer.env, "mixed").low_light_strength == EXAM_LIGHT


def test_training_and_its_exam_share_the_compiled_reset() -> None:
    config = _config(_source(0.0))
    assert level0env.program_key(config) == level0env.program_key(
        replace(config, low_light_strength=TRAINING_LOW_LIGHT)
    )
