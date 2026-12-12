"""The env state holds per-map tables once per map, so a batch's size does not scale with the map's area count."""

from __future__ import annotations

import jax
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config, Level0State
from mapgen.sim.rehearsal import mix_episodes
from tests.sim.test_rehearsal import AIM_WEIGHTS, MOVEMENT_WEIGHTS, Source, _config

GATE_BATCH = 16384
# Bytes the mixed gate-size batch may hold in total (the per-episode leaves, at 16,384 episodes, take well under this).
GATE_BUDGET = 3 * 2**30


def _shapes(areas: int) -> dict[str, tuple[int, ...]]:
    config = Level0Config(
        batch=4, episode_seconds=2.0, reward_weights=AIM_WEIGHTS, min_areas=areas, min_degree=areas // 4
    )
    state = jax.eval_shape(lambda k: level0env.reset(k, config)[0], jax.random.key(0))
    shapes = {}
    for name in Level0State._fields:
        if name in level0env.SHARED_FIELDS:
            continue
        for i, leaf in enumerate(jax.tree.leaves(getattr(state, name))):
            shapes[f"{name}.{i}"] = tuple(leaf.shape[1:])
    return shapes


def test_no_per_episode_leaf_scales_with_the_area_count() -> None:
    small, large = _shapes(64), _shapes(256)
    assert small.keys() == large.keys()
    assert {k: (small[k], large[k]) for k in small if small[k] != large[k]} == {}


def test_a_gate_size_mixed_batch_fits_the_memory_budget() -> None:
    own = Source(_config(AIM_WEIGHTS, batch=GATE_BATCH, min_areas=256, min_degree=21))
    movement = Source(_config(MOVEMENT_WEIGHTS, batch=GATE_BATCH, min_areas=256, min_degree=21))
    state = jax.eval_shape(lambda key: mix_episodes(own, [movement], 0.25, key)[0], jax.random.key(0))
    total = sum(int(np.prod(x.shape)) * x.dtype.itemsize for x in jax.tree.leaves(state))
    assert state.step.shape[0] == GATE_BATCH
    assert total <= GATE_BUDGET
