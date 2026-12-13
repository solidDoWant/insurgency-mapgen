"""`positionalexam.standing` on the nav ground keeps its memory bounded as the batch grows."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, positionalexam
from mapgen.sim.level0env import Level0Config


def _state(batch: int) -> level0env.Level0State:
    config = Level0Config(batch=batch, episode_seconds=2.0, min_areas=96, min_degree=12)
    return level0env.reset(jax.random.key(0), config)[0]


def _temp_bytes(batch: int) -> int:
    state = _state(batch)
    points = state.motors.position[:, :1]
    compiled = jax.jit(positionalexam.standing).lower(state, points).compile()
    analysis = compiled.memory_analysis()
    assert analysis is not None
    return int(analysis.temp_size_in_bytes)


def test_the_nav_ground_check_uses_no_more_memory_for_a_bigger_batch() -> None:
    small, large = _temp_bytes(positionalexam.NAV_GROUP), _temp_bytes(positionalexam.NAV_GROUP * 8)
    assert large < 2 * small


def test_standing_on_the_nav_ground_matches_the_ground_height_of_each_point() -> None:
    batch = positionalexam.NAV_GROUP * 2 + 5
    state = _state(batch)
    points = state.motors.position[:, :1] + jnp.array([0.0, 0.0, 200.0])
    points = jnp.concatenate([points, state.motors.position[:, :1]], axis=1)
    got = np.asarray(positionalexam.standing(state, points))
    ground = np.asarray(
        jax.vmap(
            lambda ep, pts: jax.vmap(lambda p: level0env.on_ground(ep, p)[2])(pts), in_axes=(level0env.EPISODE_AXES, 0)
        )(state, points)
    )
    want = np.abs(ground - np.asarray(points)[..., 2]) <= level0env.STEP_HEIGHT
    assert not bool(np.asarray(state.has_hull).any())
    assert got.tolist() == want.tolist()
    assert got[:, 0].tolist() == [False] * batch
    assert got[:, 1].all()
