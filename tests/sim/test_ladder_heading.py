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


class _Ladder:
    """A ladder micro-map with the far area's centre moved far on along the climb, as on a map of dense areas,
    where a move point a few units on is nearest to the bot's own area."""

    def __init__(self) -> None:
        config = Level0Config(
            stage=LEVEL0_MOVEMENT.stage, ladder_training=True, fixed_maps=(micro_map("ladder", 2, 0),), batch=4
        )
        state, _ = level0env.reset(jax.random.PRNGKey(0), config)
        ends = np.asarray(state.ladder_ends[0])  # areas x degree x 2 x 3
        self.area, slot = map(int, np.argwhere(~np.isnan(ends[:, :, 0, 0]))[0])
        self.foot = jnp.asarray(ends[self.area, slot, 0])
        centers = np.asarray(state.centers[0]).copy()
        self.far = int(np.asarray(state.links[0])[self.area, slot])
        run = (centers[self.far] - centers[self.area])[:2]
        self.unit = jnp.asarray(np.append(run / np.linalg.norm(run), 0.0))
        centers[self.far] = centers[self.far] + 300.0 * np.asarray(self.unit)
        self.centers = centers
        self.state = state._replace(centers=jnp.asarray(state.centers).at[0].set(jnp.asarray(centers)))
        self.batch = config.batch

    def nearest_area(self, point: jax.Array) -> int:
        count = self.state.area_count[0]
        return int(level0env._area_of(jnp.asarray(self.centers), count, point, level0env.HEADING_HEIGHT_WEIGHT))

    def mounted(self, position: jax.Array, point: jax.Array, route_area: int) -> bool:
        """Whether a bot at `position` with move point `point`, whose route goes next to `route_area`, mounts."""

        def tile(x: jax.Array) -> jax.Array:
            return jnp.broadcast_to(x, (self.batch, 2, 3))

        going = jnp.ones((self.batch, 2), jnp.bool_)
        _, link, _ = jax.vmap(level0env.climb_ladders, in_axes=(level0env.EPISODE_AXES, 0, 0, 0, 0))(
            self.state, tile(position), tile(point), going, tile(jnp.asarray(self.centers[route_area]))
        )
        return bool(np.asarray(link[:, 0] >= 0).all())


def test_a_move_offset_up_the_ladder_mounts_on_arrival() -> None:
    ladder = _Ladder()
    point = ladder.foot + 10.0 * ladder.unit  # nearest to the bot's own area, not the far one
    assert ladder.nearest_area(point) == ladder.area
    assert ladder.mounted(ladder.foot, point, ladder.far)
    # Still mounts on the approach side, 20 units short of the foot.
    assert ladder.mounted(ladder.foot - 20.0 * ladder.unit, point + 10.0 * ladder.unit, ladder.far)


def test_a_route_that_passes_a_ladder_foot_without_taking_it_does_not_mount() -> None:
    ladder = _Ladder()
    point = ladder.foot + 10.0 * ladder.unit
    assert not ladder.mounted(ladder.foot, point, ladder.area)


def test_a_bot_behind_the_foot_or_moving_away_does_not_mount() -> None:
    ladder = _Ladder()
    # Past the foot (on the far side of it) and moving on, or at the foot and moving away.
    assert not ladder.mounted(ladder.foot + 10.0 * ladder.unit, ladder.foot + 30.0 * ladder.unit, ladder.far)
    assert not ladder.mounted(ladder.foot, ladder.foot - 10.0 * ladder.unit, ladder.far)
    assert not ladder.mounted(ladder.foot, ladder.foot, ladder.far)  # no heading, no mount


def test_a_move_point_at_the_mount_angle_limit_mounts_and_one_past_it_does_not() -> None:
    ladder = _Ladder()
    perpendicular = jnp.asarray([-float(ladder.unit[1]), float(ladder.unit[0]), 0.0])
    for degrees, expected in ((59.0, True), (61.0, False)):
        turn = np.radians(degrees)
        point = ladder.foot + 10.0 * (np.cos(turn) * ladder.unit + np.sin(turn) * perpendicular)
        assert ladder.mounted(ladder.foot, point, ladder.far) == expected, degrees
