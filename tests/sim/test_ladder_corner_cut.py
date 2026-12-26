from __future__ import annotations

from dataclasses import replace
from typing import TypedDict, Unpack

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0io, level0order
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.hullfield import SAFE_DROP
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import LADDER_SIZES, micro_map
from mapgen.sim.movement import RUN_SPEED
from tests.sim.test_hullfall import _ledge_yard


class _Extra(TypedDict, total=False):
    episode_seconds: float


def _config(**extra: Unpack[_Extra]) -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=16,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
        **extra,
    )


def _nearest(centers: np.ndarray, count: int, point: np.ndarray) -> int:
    return int(np.argmin(np.linalg.norm(centers[:count] - point, axis=-1)))


def _short_of_the_foot(back: float) -> tuple[level0env.Level0State, np.ndarray, np.ndarray]:
    """A fresh ladder state with each learner `back` units short of the foot of the ladder its route climbs, on the
    line from the foot area's centre to the ladder, and its waypoint still the foot area's centre: a bot that cut
    the corner past that centre. Also the unit direction of each ladder and the episodes whose route takes one."""
    state, _ = level0env.reset(jax.random.key(0), _config())
    batch = int(state.map_id.shape[0])
    positions = np.asarray(state.motors.position).copy()
    progress = np.asarray(state.progress).copy()
    units = np.zeros((batch, 3))
    taken = np.zeros(batch, bool)
    for i in range(batch):
        m = int(state.map_id[i])
        centers, count = np.asarray(state.centers[m]), int(state.area_count[i])
        links, ends = np.asarray(state.links[m]), np.asarray(state.ladder_ends[m])
        route = np.asarray(state.route[i])
        areas = [_nearest(centers, count, p) for p in route]
        for k in range(len(areas) - 1):
            a, b = areas[k], areas[k + 1]
            slots = np.flatnonzero((links[a] == b) & ~np.isnan(ends[a, :, 0, 0]))
            if a != b and slots.size:
                foot = ends[a, slots[0], 0]
                run = foot[:2] - centers[a][:2]
                unit = np.append(run / np.linalg.norm(run), 0.0)
                positions[i, 0] = foot - back * unit
                progress[i] = k
                units[i] = unit
                taken[i] = True
                break
    motors = state.motors._replace(position=jnp.asarray(positions, jnp.float32))
    moved = state._replace(motors=motors, progress=jnp.asarray(progress, jnp.int32))
    return moved, units, taken


def _toward(points: np.ndarray) -> level0env.Policy:
    def policy(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
        n = obs.time.shape[0]
        point = jnp.broadcast_to(jnp.asarray(points, jnp.float32), (n, 3))
        return idle_intents(n)._replace(has_move_point=jnp.ones(n, jnp.bool_), move_point=point)

    return policy


def test_a_bot_that_cut_the_corner_to_the_foot_sees_the_ladder_as_the_next_link() -> None:
    state, _, taken = _short_of_the_foot(10.0)
    assert taken.sum() >= 8
    result = level0env.step(state, idle_intents(taken.size))
    flag = np.asarray(result.observation.next_link)[:, 0]
    assert (flag[taken] == 1.0).all()


def test_a_bot_that_cut_the_corner_to_the_foot_mounts_the_ladder_by_facing_it() -> None:
    # The bot walks from 30 units short of the foot to a point 5 units short of it. The point is nearest the bot's
    # own area, so only the mount by facing can put the bot on the ladder.
    state, units, taken = _short_of_the_foot(30.0)
    policy = _toward(np.asarray(state.motors.position)[:, 0] + 25.0 * units)
    obs = level0env.reset(jax.random.key(0), _config())[1]
    mounted = np.zeros(taken.size, bool)
    for k in jax.random.split(jax.random.key(1), 10):
        result = level0env.step(state, policy(obs, k))
        state, obs = result.state, result.observation
        mounted |= np.asarray(state.climb_link)[:, 0] >= 0
    assert mounted[taken].all()


def _on_ground(state: level0env.Level0State, episode: int, point: np.ndarray) -> np.ndarray:
    one = jax.tree.map(
        lambda x: x[episode] if hasattr(x, "ndim") and x.ndim and x.shape[0] == state.map_id.shape[0] else x, state
    )
    return np.asarray(level0env.on_ground(one, jnp.asarray(point, jnp.float32)))


def test_walking_past_a_ladder_foot_keeps_a_bot_on_the_floor_it_walks() -> None:
    state, _ = level0env.reset(jax.random.key(0), _config())
    m = int(state.map_id[0])
    centers, links = np.asarray(state.centers[m]), np.asarray(state.links[m])
    ends = np.asarray(state.ladder_ends[m])
    for area, slot in np.argwhere(~np.isnan(ends[:, :, 0, 0])):
        foot, top = ends[area, slot]
        far = centers[links[area, slot]]
        run = far[:2] - centers[area][:2]
        run = np.append(run / np.linalg.norm(run), 0.0)
        across = np.array([-run[1], run[0], 0.0])
        # Points past the foot, most of the way to the far area's centre and beside the ladder, at the foot's
        # height: the places one step past the ground a bot stands on can reach.
        for along in np.linspace(5.0, 0.75 * float(np.linalg.norm((far - foot)[:2])), 8):
            for side in (-30.0, 0.0, 30.0):
                point = foot + along * run + side * across
                height = _on_ground(state, 0, point)[2]
                assert abs(height - foot[2]) <= level0env.STEP_HEIGHT, (area, along, side, height)
        # The far end's own ground is still ground to a bot at its height.
        assert abs(_on_ground(state, 0, top + 30.0 * run)[2] - top[2]) <= level0env.STEP_HEIGHT


def test_a_walk_off_the_ledge_on_a_ladder_route_is_paid_as_a_fall() -> None:
    # A plateau higher than the safe drop, with a ladder down from it; the bot walks off the plateau's edge away
    # from the ladder, onto the ground.
    config = replace(
        _config(episode_seconds=9.0),
        batch=8,
        fixed_maps=None,
        region_sources={"ledge_coop": _ledge_yard(True, top=SAFE_DROP + 100.0)},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(0), config)
    fell = np.zeros(config.batch, bool)
    for k in jax.random.split(jax.random.key(1), config.steps):
        result = level0env.step(state, _toward(np.array([400.0, 300.0, 0.0]))(obs, k))
        state, obs = result.state, result.observation
        fell |= np.asarray(result.info.fell)
    assert fell.any()


def test_a_ladder_rollout_is_byte_identical_for_the_same_seed() -> None:
    config = _config()

    def play() -> bytes:
        out = level0env.rollout(jax.random.key(4), config, level0env.walking_policy)
        return np.asarray(out.rewards).tobytes() + np.asarray(out.observations.position).tobytes()

    assert play() == play()


def _follow_next_link(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """A bot driven through the learner's action path (`level0io.action_intents`, no requested speed) that reads only
    the learner's next-link input: it walks at the ladder's foot and then up its face, and on a walk aims past the
    next area's centre, so its move points never land on a centre, as a network's do not. It turns its view to the way
    it asks for: a bot mounts a ladder only when it looks at it."""
    link = obs.next_link
    ladder = link[:, 0] > 0.5
    foot, top = link[:, 1:4], link[:, 4:7]
    short_of_foot = jnp.linalg.norm(foot[:, :2], axis=-1) * level0io.MOVE_SCALE > 8.0
    offset = jnp.where((ladder & short_of_foot)[:, None], foot + 0.3 * (top - foot), 1.5 * top)
    offset = jnp.where(jnp.any(link != 0.0, axis=-1)[:, None], offset, 0.0)
    action = jnp.zeros((obs.time.shape[0], level0io.ACTION), jnp.float32).at[:, :3].set(offset)
    way = jnp.degrees(jnp.arctan2(offset[:, 1], offset[:, 0]))
    turn = jnp.where(jnp.linalg.norm(offset[:, :2], axis=-1) > 1e-6, (way - obs.yaw + 180.0) % 360.0 - 180.0, 0.0)
    action = action.at[:, level0io.MOVE].set(turn / level0io.VIEW_SCALE)
    return level0io.action_intents(obs.position, action, lambda: obs.position)


def test_a_bot_on_the_learners_action_path_reaches_the_far_end_of_its_ladders() -> None:
    maps = tuple(micro_map("ladder", size, seed) for size in LADDER_SIZES for seed in range(4))
    config = replace(_config(), batch=64, fixed_maps=maps, orders=True)
    state, obs = level0env.reset(jax.random.key(3), config)
    goal, lengths = state.goal, np.asarray(state.steps)
    assert obs.order is not None
    # An order to walk or crouch is slower than the episode's time allows for this bot, which never sees the order's
    # gait: only the episodes ordered to run on their feet are held to arriving.
    runs = np.asarray(level0order.ordered_speed(obs.order)) >= RUN_SPEED
    step, policy = jax.jit(level0env.step), jax.jit(_follow_next_link)
    reached = np.zeros(config.batch, bool)
    for t in range(int(lengths.max())):
        result = step(state, policy(obs, jax.random.key(t)))
        state, obs = result.state, result.observation
        near = np.asarray(level0env.within_reach(state.motors.position[:, level0env.LEARNER], goal))
        reached |= near & (t < lengths)
    # Read from the waypoint, which this bot never touches, the next link pointed back down the ladder after the
    # climb, and 36 of these 64 episodes arrived.
    assert reached[runs].sum() >= runs.sum() * 7 // 8


def test_the_route_index_takes_the_later_visit_of_an_area_the_route_turns_back_through() -> None:
    centers = jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]], jnp.float32)
    count = jnp.int32(3)
    route = centers[jnp.asarray([0, 1, 2, 1, 0])]
    in_second = jnp.asarray([95.0, 5.0, 0.0], jnp.float32)
    assert int(level0env.route_index(centers, count, route, jnp.int32(0), in_second)) == 1
    assert int(level0env.route_index(centers, count, route, jnp.int32(2), in_second)) == 3
    ahead = level0env.route_ahead(centers, count, route, jnp.int32(2), in_second)
    np.testing.assert_array_equal(np.asarray(ahead), [0.0, 0.0, 0.0])
    off_route = jnp.asarray([210.0, 0.0, 0.0], jnp.float32)
    assert int(level0env.route_index(centers, count, route, jnp.int32(3), off_route)) == 3


def test_a_step_moves_the_learners_route_index_to_the_area_it_stands_in() -> None:
    state, _ = level0env.reset(jax.random.key(0), _config())
    batch = int(state.map_id.shape[0])
    positions = np.asarray(state.motors.position).copy()
    expected = np.zeros(batch, int)
    for i in range(batch):
        m = int(state.map_id[i])
        centers, count = np.asarray(state.centers[m]), int(state.area_count[i])
        areas = [_nearest(centers, count, p) for p in np.asarray(state.route[i])]
        later = next(k for k in range(1, len(areas)) if areas[k] != areas[0])
        expected[i] = areas.index(areas[later])
        positions[i, 0] = np.asarray(state.route[i, later])
    motors = state.motors._replace(position=jnp.asarray(positions, jnp.float32))
    result = level0env.step(state._replace(motors=motors), idle_intents(batch))
    assert np.asarray(state.route_at).tolist() == [0] * batch
    assert np.asarray(result.state.route_at).tolist() == expected.tolist()


def test_the_route_place_does_not_skip_a_loop_the_bot_has_not_walked() -> None:
    centers = jnp.asarray([[x * 100.0, 0.0, 0.0] for x in range(4)], jnp.float32)
    count = jnp.int32(4)
    # Areas 0, 1, 2, 3 (the goal side of a loop), 2, 1 then back to 0: the bot cuts from area 1 into the last visit
    # of area 0 without walking the loop.
    route = centers[jnp.asarray([0, 1, 2, 3, 2, 1, 0, 1])]
    in_zero = jnp.asarray([5.0, 0.0, 0.0], jnp.float32)
    in_two = jnp.asarray([205.0, 0.0, 0.0], jnp.float32)
    assert int(level0env.route_index(centers, count, route, jnp.int32(1), in_zero)) == 1
    assert int(level0env.route_index(centers, count, route, jnp.int32(1), in_two)) == 2
    ahead = level0env.route_ahead(centers, count, route, jnp.int32(1), in_zero)
    np.testing.assert_array_equal(np.asarray(ahead), np.asarray(route[2]))


def test_the_order_points_at_the_goal_while_the_bot_is_in_the_goals_area_where_the_route_turns_back() -> None:
    config = replace(_config(), batch=4, orders=True)
    state, _ = level0env.reset(jax.random.key(0), config)
    batch = int(state.map_id.shape[0])
    m = int(state.map_id[0])
    centers = np.asarray(state.centers[m])
    count = int(state.area_count[0])
    assert count >= 3
    # Up from area 0 to area 1, then straight back down: the goal is in area 1, off its centre.
    top = centers[1]
    goal = top + np.asarray([20.0, 10.0, 0.0])
    assert _nearest(centers, count, goal) == 1
    route = np.stack([centers[0], top, centers[0], centers[0]])
    route = np.tile(route[None], (batch, 1, 1)).astype(np.float32)
    padded = np.asarray(state.route).copy()
    padded[:, :4] = route
    padded[:, 4:] = centers[0]
    position = np.tile(top + np.asarray([-15.0, 0.0, 0.0]), (batch, 1))
    motors = state.motors._replace(position=state.motors.position.at[:, level0env.LEARNER].set(position))
    state = state._replace(
        route=jnp.asarray(padded, jnp.float32),
        goal=jnp.asarray(np.tile(goal, (batch, 1)), jnp.float32),
        motors=motors,
        route_order=jnp.ones(batch, jnp.bool_),
        progress=jnp.ones(batch, jnp.int32),
        route_at=None if state.route_at is None else jnp.ones(batch, jnp.int32),
    )
    ordered = level0env._ordered_now(state)
    np.testing.assert_allclose(np.asarray(ordered.move_point), np.tile(goal, (batch, 1)), atol=1e-3)
