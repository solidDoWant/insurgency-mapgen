"""Level 0 with orders reads where its route goes after the order's move point (the lookahead), from its own route
in training and from level 1's route skill under the hook, so it can carry its speed through a waypoint."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, trainer
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.jaxskills import FOLLOW_ROUTE, jax_skill_params, no_goals, skill_state, skills
from mapgen.sim.level0hook import Level0Hook, _order_of
from mapgen.sim.level0io import LOOKAHEAD_FEATURES, MOVE_SCALE, Level0Input, lookahead_input
from mapgen.sim.level0order import Order, to_intents
from mapgen.sim.level0orderinput import ORDER_FEATURES
from mapgen.sim.level1env import Level0Plug, Level1Env
from mapgen.sim.policy import TeamObservations
from mapgen.sim.skill_params import SkillParams
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1env import _config as _level1_config
from tests.sim.test_level1env import _region_map, _tables, no_action_batch
from tests.sim.test_movement_route_orders import _config, _straight_to_the_order

AGENTS = 4


def test_the_builder_gives_the_point_as_an_offset_from_the_bot_and_nothing_without_a_next_point() -> None:
    position = jnp.array([10.0, 0.0, 5.0])
    point = jnp.array([110.0, -40.0, 5.0])
    ahead = np.asarray(lookahead_input(position, point, True))
    assert ahead.shape == (LOOKAHEAD_FEATURES,)
    np.testing.assert_allclose(ahead, [100 / MOVE_SCALE, -40 / MOVE_SCALE, 0.0, 1.0], rtol=1e-6)
    assert (np.asarray(lookahead_input(position, point, False)) == 0.0).all()


def test_the_orders_input_holds_the_lookahead_before_the_order() -> None:
    _, obs = level0env.reset(jax.random.key(3), _config())
    assert np.asarray(obs.lookahead).shape == (32, LOOKAHEAD_FEATURES)
    features = np.asarray(trainer.features(obs))
    assert features.shape[-1] == trainer.feature_count(orders=True) + 3 * obs.ray_dist.shape[-1]
    order_width = ORDER_FEATURES
    lookahead = features[:, -order_width - LOOKAHEAD_FEATURES : -order_width]
    np.testing.assert_array_equal(lookahead, np.asarray(obs.lookahead))


def _areas(centers: np.ndarray, count: int, points: np.ndarray) -> np.ndarray:
    distance = np.linalg.norm(centers[None, :count] - points[:, None], axis=-1)
    return np.asarray(distance.argmin(axis=1))


def _goal_ends(route: np.ndarray, goal: np.ndarray) -> list[int]:
    """The indices of the route points whose segment from the point before it holds the goal: more than one when the
    route walks the goal's segment again, back and forth."""

    def gap(j: int) -> float:
        run = route[j] - route[j - 1]
        share = float(np.clip(np.dot(goal - route[j - 1], run) / max(float(np.dot(run, run)), 1e-9), 0.0, 1.0))
        return float(np.linalg.norm(goal - (route[j - 1] + share * run)))

    return [j for j in range(1, len(route)) if gap(j) < 1e-2]


def _expected(  # noqa: PLR0917
    centers: np.ndarray, count: int, route: np.ndarray, index: int, move_point: np.ndarray, end: int, goal: np.ndarray
) -> np.ndarray:
    """The route point after the move point's area, read off the whole route: the first point, from the move point's
    own visit on, in another area, and no further than the point `end` that ends the goal's segment. None when the
    route ends in the move point's area, or the move point is that end or the goal: the order goes no further than
    the goal."""
    if (move_point == route[end]).all() or (move_point == goal).all():
        return np.full(3, np.nan)
    areas = _areas(centers, count, route)
    own = _areas(centers, count, move_point[None])[0]
    visit = next(j for j in range(index, len(route)) if areas[j] == own)
    after = [k for k in range(visit + 1, len(route)) if areas[k] != own]
    if after and after[0] >= end:
        return np.asarray(route[end])
    return route[after[0]] if after else np.full(3, np.nan)


def test_the_lookahead_is_the_route_point_one_area_past_the_move_point_at_every_step() -> None:
    state, obs = level0env.reset(jax.random.key(3), _config())
    centers = np.asarray(state.centers)[0]
    checked = 0
    for index in range(40):
        position = np.asarray(obs.position)
        for episode in range(position.shape[0]):
            route = np.asarray(state.route)[episode]
            # Each segment that holds the goal gives one reading of where the order ends; the lookahead must match one.
            ahead = np.asarray(obs.lookahead)[episode]
            readings = []
            for end in _goal_ends(route, np.asarray(state.goal)[episode]):
                point = _expected(
                    centers,
                    int(np.asarray(state.area_count)[episode]),
                    route,
                    int(np.asarray(state.route_at)[episode]),
                    np.asarray(state.order.move_point)[episode],
                    end,
                    np.asarray(state.goal)[episode],
                )
                if np.isnan(point).any():
                    readings.append(np.zeros(4, np.float32))
                else:
                    readings.append(np.append((point - position[episode]) / MOVE_SCALE, 1.0))
            assert readings
            assert any(np.allclose(ahead, reading, rtol=1e-5, atol=1e-5) for reading in readings)
            checked += int(ahead[3] == 1.0)
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        state, obs = result.state, result.observation
    assert checked > 32 * 30


def test_the_lookahead_has_no_next_point_when_the_move_point_is_the_routes_last() -> None:
    centers = jnp.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [300.0, 0.0, 0.0]])
    route = jnp.array([centers[0], centers[1], centers[2], centers[3], centers[3], centers[3]])
    point, has_next = level0env.route_lookahead(centers, jnp.int32(4), route, jnp.int32(1), centers[2])
    assert bool(has_next)
    np.testing.assert_array_equal(np.asarray(point), np.asarray(centers[3]))
    _, has_next = level0env.route_lookahead(centers, jnp.int32(4), route, jnp.int32(2), centers[3])
    assert not bool(has_next)


def test_a_movement_episode_without_a_route_order_has_no_lookahead() -> None:
    # The movement batch with half its episodes not issuing their order along the route, as the other order stages
    # do: the same shapes, so it runs on the reset and step already compiled for the movement tests.
    state, obs = level0env.reset(jax.random.key(3), _config())
    off = np.arange(state.route_order.shape[0]) % 2 == 1
    state = state._replace(route_order=state.route_order & jnp.asarray(~off))
    for index in range(3):
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        state, obs = result.state, result.observation
        ahead = np.asarray(obs.lookahead)
        assert (ahead[off] == 0.0).all()
        # The episodes that still follow the route keep theirs, so the test tells the two apart.
        assert (ahead[~off, 3] == 1.0).any()


def _hook_lookaheads(centers: np.ndarray, positions: np.ndarray, move_next: np.ndarray) -> np.ndarray:
    """What the level-1 hook builds for bots at `positions` whose order names the area `move_next` after its move
    area, on a map whose area `i` has the id `i` and the centre `centers[i]`."""
    hook = mock.Mock(spec=Level0Hook, policies=SimpleNamespace(_ids=jnp.arange(centers.shape[0])))
    batch = mock.Mock(spec=JaxBatch, _centers=jnp.asarray(centers))
    built = Level0Hook._lookaheads(hook, batch, jnp.asarray(positions), jnp.asarray(move_next, jnp.int32))
    return np.asarray(built)


def test_the_environment_and_the_hook_give_the_same_lookahead_on_the_same_route() -> None:
    state, obs = level0env.reset(jax.random.key(3), _config())
    centers = np.asarray(state.centers)[0]
    count = int(np.asarray(state.area_count)[0])
    for index in range(20):
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        state, obs = result.state, result.observation
        own = np.asarray(obs.lookahead)
        position = np.asarray(obs.position)
        # The area level 1's route skill names after the move area: the area of the environment's lookahead point.
        points = position + own[:, :3] * MOVE_SCALE
        move_next = np.where(own[:, 3] == 1.0, _areas(centers, count, points), -1)
        np.testing.assert_allclose(_hook_lookaheads(centers[:count], position, move_next), own, rtol=1e-5, atol=1e-4)


def test_the_hook_has_no_lookahead_without_a_next_area() -> None:
    built = _hook_lookaheads(np.zeros((3, 3), np.float32), np.ones((2, 3), np.float32), np.array([-1, -1]))
    assert (built == 0.0).all()


def _route_obs(area: int, time: float) -> TeamObservations:
    return TeamObservations(
        time=jnp.float32(time),
        players=jnp.asarray([1], jnp.int32),
        active=jnp.bool_(True),
        alive=jnp.ones(1, jnp.bool_),
        positions=jnp.zeros((AGENTS, 3), jnp.float32),
        nav_area=jnp.asarray([area], jnp.int32),
        enemies=jnp.zeros((1, AGENTS), jnp.bool_),
        squared_distance=jnp.zeros((1, AGENTS), jnp.float32),
        objective_index=jnp.int32(0),
        counterattack=jnp.bool_(False),
    )


def test_the_route_skill_names_the_waypoint_after_the_one_it_walks_to() -> None:
    goals = no_goals(1, 6)._replace(
        kind=jnp.asarray([FOLLOW_ROUTE], jnp.int32),
        waypoints=jnp.asarray([[1, 2, 3, 4, -1, -1]], jnp.int32),
        count=jnp.asarray([4], jnp.int32),
        depart_at=jnp.asarray([0.0], jnp.float32),
    )
    state = skill_state(1, AGENTS, 6)
    params = jax_skill_params(SkillParams())
    walked = []
    # The bot reaches each waypoint in turn, a decision apart.
    for step, area in enumerate((1, 2, 3, 4)):
        intents, state = skills(_route_obs(area, float(step)), goals, state, params, jax.random.key(step))
        order = _order_of(jax.tree.map(lambda leaf: leaf[0], intents))
        walked.append((int(intents.move_to[0]), int(intents.move_next[0]), int(order.move_next)))
    assert walked == [(2, 3, 3), (3, 4, 4), (4, -1, -1), (4, -1, -1)]


def test_a_skill_that_follows_no_route_names_no_next_area() -> None:
    goals = no_goals(1, 6)
    state = skill_state(1, AGENTS, 6)
    intents, _ = skills(_route_obs(1, 0.0), goals, state, jax_skill_params(SkillParams()), jax.random.key(5))
    assert int(intents.move_next[0]) == -1


def _reads_its_lookahead(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Stands still, and remembers where it stood, the lookahead it read and the order's area and next area."""
    del params, carry
    read = (jnp.asarray(own.position), jnp.asarray(own.lookahead), jnp.asarray(order.move_to), order.move_next)
    return to_intents(order), read


def test_the_hook_gives_level0_the_route_skills_next_waypoint_in_level1env() -> None:
    env = Level1Env(
        _region_map(),
        _level1_config(1),
        3,
        explosive_tables=_tables(),
        level0=Level0Plug(
            _reads_its_lookahead, None, (jnp.zeros(3), jnp.zeros(LOOKAHEAD_FEATURES), jnp.int32(-1), jnp.int32(-1))
        ),
        hull_field=_fixture_field(),
    )
    areas = sorted(env.sim_map.areas, key=lambda a: a.id)
    route = [areas[-1].id, areas[-2].id, areas[-3].id, -1]
    base = no_action_batch(env)
    shape = base.kind.shape
    action = base._replace(
        kind=jnp.full(shape, FOLLOW_ROUTE, jnp.int32),
        waypoints=jnp.broadcast_to(jnp.asarray(route, jnp.int32), (*shape, len(route))),
    )
    for _ in range(3):
        env.step(action)
    hook = env._level0_hook
    assert hook is not None
    tree = jax.tree_util.tree_unflatten(hook._tree, [env.batch.hook_state[0][n] for n in hook._names])
    position, lookahead, move_to, move_next = (np.asarray(x) for x in tree["carry"].net)
    # One row of the carry per round and learner.
    alive = np.asarray(env.batch.alive)[:, : env.learners]
    assert alive.any()
    centers = {a.id: np.asarray(a.center, np.float32) for a in areas}
    for bot in zip(*np.nonzero(alive), strict=True):
        # The order walks to a waypoint of the route that has one after it, and names that one next.
        walking = route.index(int(move_to[bot]))
        assert walking < 2
        assert int(move_next[bot]) == route[walking + 1]
        expected = (centers[route[walking + 1]] - position[bot]) / MOVE_SCALE
        np.testing.assert_allclose(lookahead[bot][:3], expected, rtol=1e-5, atol=1e-4)
        assert lookahead[bot][3] == 1.0
