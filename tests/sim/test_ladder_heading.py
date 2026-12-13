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


def test_a_move_offset_up_the_ladder_mounts_on_arrival() -> None:
    """A bot at the foot whose move point lies on toward the far area, though nearest to its own
    area's centre, mounts;
    one whose point lies the other way does not."""
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage, ladder_training=True, fixed_maps=(micro_map("ladder", 2, 0),), batch=4
    )
    state, _ = level0env.reset(jax.random.PRNGKey(0), config)
    ends = np.asarray(state.ladder_ends[0])  # areas x degree x 2 x 3
    area, slot = map(int, np.argwhere(~np.isnan(ends[:, :, 0, 0]))[0])
    foot = jnp.asarray(ends[area, slot, 0])
    centers = np.asarray(state.centers[0])
    far = int(np.asarray(state.links[0])[area, slot])
    run = np.asarray(centers[far] - centers[area])[:2]
    unit = np.append(run / np.linalg.norm(run), 0.0)
    positions = jnp.broadcast_to(foot, (config.batch, 2, 3))

    def mounted(point: jax.Array) -> bool:
        heading = jnp.broadcast_to(point, (config.batch, 2, 3))
        going = jnp.ones((config.batch, 2), jnp.bool_)
        _, link, _ = jax.vmap(level0env.climb_ladders, in_axes=(level0env.EPISODE_AXES, 0, 0, 0))(
            state, positions, heading, going
        )
        return bool(np.asarray(link[:, 0] >= 0).all())

    # The far area's centre lies far on along the climb (as on a map of dense areas, where a point a few tens of
    # units off the waypoint is nearest to another area), so a point 10 units on is nearest to the bot's own area.
    centers = centers.copy()
    centers[far] = centers[far] + 300.0 * unit
    state = state._replace(centers=jnp.asarray(state.centers).at[0].set(jnp.asarray(centers)))
    point = foot + 10.0 * jnp.asarray(unit)
    nearest = level0env._area_of(jnp.asarray(centers), state.area_count[0], point, level0env.HEADING_HEIGHT_WEIGHT)
    assert int(nearest) == area
    assert np.linalg.norm(np.asarray(foot) - centers[area]) < np.linalg.norm(np.asarray(foot) - centers[far])
    assert mounted(point)
    assert not mounted(foot - 10.0 * jnp.asarray(unit))
    assert not mounted(foot)  # no heading, no mount
