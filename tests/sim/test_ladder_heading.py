from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map
from tests.sim import parity_world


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
        return int(level0env._area_of(jnp.asarray(self.centers), count, point, 0.1))

    def mounted(
        self,
        position: jax.Array,
        point: jax.Array,
        route_area: int,
        crouched: bool = False,
        look: jax.Array | None = None,
    ) -> bool:
        """Whether a bot at `position` with move point `point`, whose route goes next to `route_area`, mounts. It looks
        along `look`, or where it goes."""
        to = np.asarray(point - position if look is None else look)
        yaw = float(np.degrees(np.arctan2(to[1], to[0])))

        def tile(x: jax.Array) -> jax.Array:
            return jnp.broadcast_to(x, (self.batch, 2, 3))

        going = jnp.ones((self.batch, 2), jnp.bool_)
        _, link, _ = jax.vmap(level0env.climb_ladders, in_axes=(level0env.EPISODE_AXES, 0, 0, 0, 0, 0, 0))(
            self.state,
            tile(position),
            tile(point),
            going,
            tile(jnp.asarray(self.centers[route_area])),
            jnp.full((self.batch, 2), crouched),
            jnp.full((self.batch, 2), yaw, jnp.float32),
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
    # Well past the foot (on the far side of it) and moving on, or at the foot and moving away.
    assert not ladder.mounted(ladder.foot + 30.0 * ladder.unit, ladder.foot + 50.0 * ladder.unit, ladder.far)
    assert not ladder.mounted(ladder.foot, ladder.foot - 10.0 * ladder.unit, ladder.far)
    assert not ladder.mounted(ladder.foot, ladder.foot, ladder.far)  # no heading, no mount


def test_a_move_point_at_the_mount_angle_limit_mounts_and_one_past_it_does_not() -> None:
    ladder = _Ladder()
    perpendicular = jnp.asarray([-float(ladder.unit[1]), float(ladder.unit[0]), 0.0])
    for degrees, expected in ((59.0, True), (61.0, False)):
        turn = np.radians(degrees)
        point = ladder.foot + 10.0 * (np.cos(turn) * ladder.unit + np.sin(turn) * perpendicular)
        assert ladder.mounted(ladder.foot, point, ladder.far) == expected, degrees


def test_a_view_at_the_mount_angle_limit_mounts_and_one_past_it_does_not() -> None:
    ladder = _Ladder()
    across = jnp.asarray([-float(ladder.unit[1]), float(ladder.unit[0]), 0.0])
    straight = ladder.foot + 10.0 * ladder.unit
    for degrees, expected in ((0.0, True), (59.0, True), (61.0, False), (90.0, False), (180.0, False)):
        turn = np.radians(degrees)
        for side in (-1.0, 1.0):
            look = np.cos(turn) * ladder.unit + side * np.sin(turn) * across
            assert ladder.mounted(ladder.foot, straight, ladder.far, look=look) == expected, (degrees, side)
    # A bot that does not own its view looks where it goes (NaN), as nothing turns its view.
    assert ladder.mounted(ladder.foot, straight, ladder.far, look=jnp.full(3, jnp.nan))
    assert not ladder.mounted(ladder.foot, ladder.foot + 10.0 * across, ladder.far, look=jnp.full(3, jnp.nan))
    # The way it goes only has to lead into the ladder.
    slant = ladder.foot + 10.0 * (np.cos(np.radians(80.0)) * ladder.unit + np.sin(np.radians(80.0)) * across)
    assert ladder.mounted(ladder.foot, slant, ladder.far, look=ladder.unit)
    assert not ladder.mounted(ladder.foot, ladder.foot - 10.0 * ladder.unit, ladder.far, look=ladder.unit)


def test_a_crouched_bot_at_the_foot_does_not_mount_by_facing() -> None:
    ladder = _Ladder()
    point = ladder.foot + 10.0 * ladder.unit
    assert ladder.mounted(ladder.foot, point, ladder.far)
    assert not ladder.mounted(ladder.foot, point, ladder.far, crouched=True)


def test_a_bot_moving_along_the_ladder_face_does_not_mount() -> None:
    ladder = _Ladder()
    face = np.asarray(
        level0env.ladder_faces(
            ladder.state._replace(map_id=jnp.int32(0)),
            jnp.int32(ladder.area),
            jnp.asarray([ladder.far] + [-1] * (ladder.state.links.shape[2] - 1)),
            jnp.asarray(ladder.centers),
        )
    )[0]
    along = jnp.asarray([-face[1], face[0], 0.0])
    # Along the face (90 degrees to its normal) there is no mount; 30 degrees off the normal there is.
    assert not ladder.mounted(ladder.foot, ladder.foot + 10.0 * along, ladder.far)
    slant = np.cos(np.radians(30.0)) * np.append(face, 0.0) + np.sin(np.radians(30.0)) * np.asarray(along)
    assert ladder.mounted(ladder.foot, ladder.foot + 10.0 * jnp.asarray(slant), ladder.far)


def test_the_mount_direction_follows_the_ladder_face_not_the_far_area_centre() -> None:
    ladder = _Ladder()
    # The two rectangles meet along x, so the ladder's face looks along +x; the far centre lies off to the side.
    bounds = jnp.asarray(ladder.state.bounds).at[0, ladder.area].set(jnp.asarray([0.0, 0.0, 100.0, 100.0]))
    bounds = bounds.at[0, ladder.far].set(jnp.asarray([100.0, 0.0, 200.0, 100.0]))
    centers = ladder.centers.copy()
    centers[ladder.area] = [50.0, 50.0, centers[ladder.area][2]]
    centers[ladder.far] = [150.0, 2050.0, centers[ladder.far][2]]
    ladder.centers = centers
    ladder.state = ladder.state._replace(
        bounds=bounds, centers=jnp.asarray(ladder.state.centers).at[0].set(jnp.asarray(centers))
    )
    foot = jnp.asarray([100.0, 50.0, float(ladder.foot[2])])
    ladder.foot = foot
    ends = jnp.asarray(ladder.state.ladder_ends)
    slot = int(np.argwhere(~np.isnan(np.asarray(ends[0, ladder.area, :, 0, 0])))[0][0])
    ends = ends.at[0, ladder.area, slot, 0].set(foot)
    ladder.state = ladder.state._replace(ladder_ends=ends)
    assert ladder.mounted(foot, foot + jnp.asarray([10.0, 0.0, 0.0]), ladder.far)
    assert not ladder.mounted(foot, foot + jnp.asarray([0.0, 10.0, 0.0]), ladder.far)


def test_a_bot_walking_into_the_foot_mounts_slightly_past_it_whatever_its_move_point_area() -> None:
    ladder = _Ladder()
    slots = [ladder.far] + [-1] * (ladder.state.links.shape[2] - 1)
    face2 = np.asarray(
        level0env.ladder_faces(
            ladder.state._replace(map_id=jnp.int32(0)),
            jnp.int32(ladder.area),
            jnp.asarray(slots),
            jnp.asarray(ladder.centers),
        )
    )[0]
    face = jnp.asarray([face2[0], face2[1], 0.0])

    # The move point is nearest to the bot's own area, so only the facing rule can mount it.
    def heads_on_from(distance: float) -> bool:
        start = ladder.foot + distance * face
        point = start + 10.0 * face
        assert ladder.nearest_area(point) == ladder.area
        return ladder.mounted(start, point, ladder.far)

    assert heads_on_from(-10.0)
    # Its hull still touches the ladder 4 units past the foot (hull half width 17), but not 30 past it.
    assert heads_on_from(4.0)
    assert not heads_on_from(30.0)


def test_a_move_point_nearest_the_far_area_does_not_mount_a_ladder_the_bot_moves_away_from() -> None:
    ladder = _Ladder()
    # The far centre is 300 units on, so a point 100 on is nearest to the far area, but the bot moves away.
    away = ladder.foot - 10.0 * ladder.unit
    assert not ladder.mounted(ladder.foot, away, ladder.far)
    along = jnp.asarray(ladder.centers[ladder.far])
    assert ladder.nearest_area(along) == ladder.far
    # Mounting needs the route to take the ladder, even when heading for the far centre.
    assert not ladder.mounted(ladder.foot - 20.0 * ladder.unit, along, ladder.area)


def test_a_move_point_straight_above_the_foot_mounts_from_the_near_side() -> None:
    ladder = _Ladder()
    above = ladder.foot + jnp.asarray([0.0, 0.0, 192.0])
    start = ladder.foot - 25.0 * ladder.unit
    assert ladder.nearest_area(above) == ladder.area
    assert ladder.mounted(start, above, ladder.far)
    # The same point seen from the far side of the foot is moving away from the ladder.
    assert not ladder.mounted(ladder.foot + 10.0 * ladder.unit, above, ladder.far)


def test_a_bot_of_level_1_ordered_to_crouch_stands_up_for_a_ladder() -> None:
    source = parity_world.yard(ladder=True)
    top = (96.0, 0.0, parity_world.PLATEAU)
    env = parity_world.level1_env(source, parity_world.FLOOR_START)
    hook: Any = env.batch.hooks[0]
    rules = hook.level0

    def crouched(carry: Any, own: Any, order: Any) -> Any:
        return rules(carry, own, order._replace(crouch=jnp.bool_(True)))

    hook.level0 = crouched
    climb = parity_world.move_to_area(env, parity_world.nearest_area(source, top))
    for _ in range(120):
        env.step(climb)
    assert np.asarray(env.batch.positions)[0, 0, 2] == pytest.approx(parity_world.PLATEAU, abs=1.0)
