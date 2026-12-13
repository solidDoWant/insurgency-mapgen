from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map


def _flat_walker(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """Heads for the next waypoint's x and y but keeps its own height, as a policy that never learned to
    ask for a height does."""
    intents = level0env.walking_policy(obs, key)
    point = intents.move_point.at[:, 2].set(obs.position[:, 2])
    return intents._replace(move_point=point)


def _climbs(policy: level0env.Policy) -> int:
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        batch=8,
    )
    state, obs = level0env.reset(jax.random.PRNGKey(0), config)
    mounted = jnp.zeros(config.batch, jnp.bool_)
    for k in jax.random.split(jax.random.PRNGKey(1), config.steps):
        result = level0env.step(state, policy(obs, k))
        state, obs = result.state, result.observation
        mounted = mounted | (state.climb_link[:, 0] >= 0)
    return int(np.asarray(mounted).sum())


def test_a_height_blind_move_point_still_mounts_the_ladder_it_heads_for() -> None:
    assert _climbs(level0env.walking_policy) > 0
    assert _climbs(_flat_walker) == _climbs(level0env.walking_policy)
