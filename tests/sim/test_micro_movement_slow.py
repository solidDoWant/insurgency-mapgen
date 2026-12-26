"""Consolidated micro-tests: movement slow."""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import fingerprint, level0env, level0io, movementexam, positionalexam, rays, trainer
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.curriculum import LEVEL0_MOVEMENT, MOVEMENT_REWARD
from mapgen.sim.jaxbatch import (
    STEP_ROOM,
    JaxBatch,
    JaxCheckpointRules,
    State,
    clear_loop_cache,
    keep_steps,
    step_traces,
)
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.jaxplay import ATTACK as _keepapart_ATTACK
from mapgen.sim.jaxplay import DEFEND as _keepapart_DEFEND
from mapgen.sim.jaxplay import spawn_agents
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.jaxstock import stock_policies
from mapgen.sim.keepapart import PUSH, push_of, pushed
from mapgen.sim.level0env import EPISODE_AXES, Level0Config, Observation, Policy, on_ground, scripted_policy
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.micromaps import micro_map
from mapgen.sim.regions import LINK_SAMPLES, RegionSource, region_around
from mapgen.sim.trainer import FEATURES, HEALTH_FEATURES, TrainConfig, Trainer, features, initial_params, level0_net
from tests.sim.jax_support import ATTACK as _step_room_ATTACK
from tests.sim.jax_support import DEFEND as _step_room_DEFEND
from tests.sim.jax_support import corridor_map
from tests.sim.support import on_motor
from tests.sim.test_grouped_nav_reads import _all_at_once, _drawn, _wiggled
from tests.sim.test_grouped_nav_reads import _state as _nav_paths_state
from tests.sim.test_movementexam import _maps, _never_climbs, _stands_still

# --- test_movement_order_ends_at_goal ---


def _config() -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=16,
        episode_seconds=9.0,
        with_target=False,
        orders=True,
        order_stage="movement",
        end_at_goal=False,
        reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 5.0},
        fixed_maps=(micro_map("corner", 8, 0),),
    )


def _straight_to_the_order(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """A bot that knows only the order: the learner's decode of a move offset straight to the order's move point."""
    del key
    assert obs.order is not None
    batch = obs.time.shape[0]
    move = (obs.order.move_point - obs.position) / level0io.MOVE_SCALE
    action = jnp.concatenate([move, jnp.zeros((batch, level0io.ACTION - level0io.MOVE))], axis=-1)
    intent = trainer.to_intent(obs, action)
    heading = jnp.degrees(jnp.arctan2(move[:, 1], move[:, 0]))
    turn = (heading - obs.yaw + 180.0) % 360.0 - 180.0
    return intent._replace(view_change=jnp.stack([turn, jnp.zeros_like(turn)], axis=-1))


def _segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    run = end - start
    share = float(np.clip(np.dot(point - start, run) / max(float(np.dot(run, run)), 1e-09), 0.0, 1.0))
    return float(np.linalg.norm(point - (start + share * run)))


def test_a_bot_that_walks_to_its_movement_order_stops_at_the_end_of_the_goals_segment_with_no_point_beyond() -> None:
    config = _config()
    state, obs = level0env.reset(jax.random.key(5), config)
    goal, route = (np.asarray(state.goal).copy(), np.asarray(state.route))
    for index in range(int(config.episode_seconds / config.dt)):
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        state, obs = (result.state, result.observation)
    assert obs.order is not None
    assert obs.lookahead is not None
    assert np.asarray(state.reached).all()
    move_point, position = (np.asarray(obs.order.move_point), np.asarray(obs.position))
    for episode in range(config.batch):
        points = np.flatnonzero(np.all(route[episode] == move_point[episode], axis=-1))
        gaps = [_segment_distance(goal[episode], route[episode, j - 1], route[episode, j]) for j in points if j > 0]
        gaps.append(float(np.linalg.norm(move_point[episode] - goal[episode])))
        assert min(gaps) < 0.01
        assert np.linalg.norm(position[episode, :2] - move_point[episode, :2]) < level0env.REACH_RADIUS
    np.testing.assert_array_equal(np.asarray(obs.lookahead), 0.0)


def test_an_order_to_a_goal_out_of_vertical_reach_stops_at_the_end_of_the_goals_segment() -> None:
    config = _config()
    state, obs = level0env.reset(jax.random.key(5), config)
    lifted = state.goal.at[:, 2].add(3.0 * level0env.VERTICAL_GAP)
    state = state._replace(goal=lifted)
    goal, route = (np.asarray(lifted).copy(), np.asarray(state.route))
    for index in range(int(config.episode_seconds / config.dt)):
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        state, obs = (result.state, result.observation)
    assert obs.order is not None
    assert obs.lookahead is not None
    move_point, position = (np.asarray(obs.order.move_point), np.asarray(obs.position))
    for episode in range(config.batch):
        points = np.flatnonzero(np.all(route[episode] == move_point[episode], axis=-1))
        gaps = [
            _segment_distance(goal[episode, :2], route[episode, j - 1, :2], route[episode, j, :2])
            for j in points
            if j > 0
        ]
        assert gaps
        assert min(gaps) < 0.01
        assert np.linalg.norm(position[episode, :2] - move_point[episode, :2]) < level0env.REACH_RADIUS
    np.testing.assert_array_equal(np.asarray(obs.lookahead), 0.0)


# --- test_movement_reward_ranking ---

_movement_reward_ranking_KINDS = ("flat", "slope", "stairs", "ladder", "drop")


def _tracks_the_route_until(seconds: float) -> Policy:
    """Follows the route's point of the moment exactly (no lag), then stands still: it stops short of the goal."""

    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        action = scripted_policy(obs, key)
        return action._replace(move_point=obs.route_point, has_move_point=obs.time < seconds)

    return policy


STOPS_SHORT = tuple(_tracks_the_route_until(s) for s in (3.0, 5.0, 6.0))

HESITATING = (_stands_still, _never_climbs, *STOPS_SHORT)


@functools.cache
def _episodes(policy: Callable[..., Any], kind: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per episode on one test map: the return, whether the bot reached the goal and whether it fell."""
    config = Level0Config(
        batch=32, episode_seconds=9.0, falling=True, reward_weights={"path_error": 0.0, **MOVEMENT_REWARD}
    )
    config = movementexam.exam_config(config, (_maps()[kind],), config.batch, holdout=False)
    k_reset, k_policy = jax.random.split(jax.random.key(3))
    state, obs = level0env.reset(k_reset, config)
    total = np.zeros(config.batch)
    reached = np.zeros(config.batch, bool)
    fell = np.zeros(config.batch, bool)
    for key in jax.random.split(k_policy, config.steps):
        result = level0env.step(state, policy(obs, key))
        state, obs = (result.state, result.observation)
        total += np.asarray(result.reward)
        reached |= np.asarray(result.info.reached)
        fell |= np.asarray(result.info.fell)
    return (total, reached, fell)


@pytest.mark.usefixtures("free_compiled_loops_each_test")
@pytest.mark.parametrize("kind", range(len(_movement_reward_ranking_KINDS)), ids=_movement_reward_ranking_KINDS)
def test_the_scripted_mover_out_earns_a_bot_that_hesitates(kind: int) -> None:
    scripted = _episodes(scripted_policy, kind)[0].mean()
    assert scripted > _episodes(_stands_still, kind)[0].mean()
    if _movement_reward_ranking_KINDS[kind] in ("stairs", "ladder", "drop"):
        assert scripted > _episodes(_never_climbs, kind)[0].mean()


@pytest.mark.usefixtures("free_compiled_loops_each_test")
@pytest.mark.parametrize("kind", range(len(_movement_reward_ranking_KINDS)), ids=_movement_reward_ranking_KINDS)
def test_every_episode_that_reaches_the_goal_without_a_fall_beats_every_one_that_does_not(kind: int) -> None:
    rows = [_episodes(p, kind) for p in (scripted_policy, *HESITATING)]
    total, reached, fell = (np.concatenate([r[i] for r in rows]) for i in range(3))
    assert (reached & ~fell).any()
    assert (~reached).any()
    assert total[reached & ~fell].min() > total[~reached].max()


# --- test_nav_paths ---


@pytest.fixture(autouse=True, scope="module")
def _forget_drawn() -> Iterator[None]:
    yield
    _drawn.cache_clear()


@pytest.mark.parametrize("budget", [1, 2**62], ids=["grouped", "all_at_once"])
def test_each_nav_path_matches_the_all_at_once_reading(
    budget: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(level0env, "NAV_BUDGET_BYTES", budget)
    state = _nav_paths_state()
    action = jax.tree.map(lambda x: jnp.zeros((x.shape[0], *x.shape[2:]), x.dtype), state.history)
    action = jax.tree.map(lambda x: x + 1, action)
    motion = jax.jit(jax.vmap(level0env._motor_phase, in_axes=(EPISODE_AXES, 0)))(state, action)
    spread = _wiggled(state, 5)
    shifted = motion._replace(
        learner=motion.learner._replace(position=spread[:, 0]), target=motion.target._replace(position=spread[:, 1])
    )
    assert state.bot_collision is None
    assert not np.asarray(state.has_hull).any()
    with caplog.at_level("INFO", logger=level0env.logger.name):
        grouped = jax.jit(lambda s, m: level0env._ground_batch(s, m)[0])(state, shifted)
    assert ("in groups" in caplog.text) == (budget == 1)
    assert ("all at once" in caplog.text) == (budget != 1)
    ends = jnp.stack([shifted.learner.position, shifted.target.position], axis=1)
    whole = _all_at_once(lambda ep, pts: jax.vmap(lambda p: level0env.on_ground(ep, p))(pts), state, ends)
    np.testing.assert_allclose(np.asarray(grouped), np.asarray(whole), rtol=1e-06, atol=0.0001)
    assert not np.array_equal(np.asarray(grouped), np.asarray(ends))


def test_a_step_gives_the_same_places_and_falls_on_either_nav_path(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    state, first_obs = _drawn()
    policy = jax.jit(level0env.scripted_policy)
    played = {}
    for budget in (1, 2**62):
        monkeypatch.setattr(level0env, "NAV_BUDGET_BYTES", budget)
        cast("Any", level0env._step_batch).clear_cache()
        caplog.clear()
        current, obs = (state, first_obs)
        trail = []
        for k in range(4):
            action = policy(obs, jax.random.key(k))
            with caplog.at_level("INFO", logger=level0env.logger.name):
                result = level0env.step(current, action)
            current, obs = (result.state, result.observation)
            trail.append((np.asarray(current.motors.position), np.asarray(result.info.fell)))
        played[budget] = trail
        assert ("in groups" in caplog.text) == (budget == 1)
        assert ("all at once" in caplog.text) == (budget != 1)
    cast("Any", level0env._step_batch).clear_cache()
    for (grouped_at, grouped_fell), (whole_at, whole_fell) in zip(played[1], played[2**62], strict=True):
        np.testing.assert_allclose(grouped_at, whole_at, rtol=1e-06, atol=0.0001)
        assert np.array_equal(grouped_fell, whole_fell)
    assert not np.array_equal(played[1][0][0], np.asarray(state.motors.position))


# --- test_drop_link_floor ---

LEDGE_X = 150.0

HIGH = 400.0


def _quad(x0: float, x1: float, z: float, base: int) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    vertices = [(x0, -100.0, z), (x1, -100.0, z), (x1, 100.0, z), (x0, 100.0, z)]
    return (vertices, [(base, base + 1, base + 2), (base, base + 2, base + 3)])


def _cliff() -> CollisionMesh:
    """A ledge at z 400 for x up to LEDGE_X, and a floor at z 0 from there on."""
    upper_v, upper_f = _quad(-100.0, LEDGE_X, HIGH, 0)
    lower_v, lower_f = _quad(LEDGE_X, 700.0, 0.0, 4)
    return CollisionMesh(upper_v + lower_v, upper_f + lower_f)


def _area(i: int, x: float, z: float) -> SimArea:
    h = 40.0
    corners = ((x - h, -h, z), (x + h, -h, z), (x + h, h, z), (x - h, h, z))
    return SimArea(i, (x, 0.0, z), 0, corners, None)


def _source() -> RegionSource:
    areas = (_area(0, 0.0, HIGH), _area(1, 96.0, HIGH), _area(2, 400.0, 0.0), _area(3, 496.0, 0.0))
    edges = (
        SimEdge(0, 1, 96.0, 1.0, "walk"),
        SimEdge(1, 0, 96.0, 1.0, "walk"),
        SimEdge(1, 2, 304.0, 1.0, "drop"),
        SimEdge(2, 3, 96.0, 1.0, "walk"),
        SimEdge(3, 2, 96.0, 1.0, "walk"),
    )
    everyone = {a.id: [b.id for b in areas] for a in areas}
    sim = SimMap("cliff_coop", None, areas, edges, visibility_matrix([a.id for a in areas], everyone), ())
    return RegionSource(sim, _cliff())


def test_the_floor_along_a_drop_link_is_the_ledge_then_the_floor_below() -> None:
    samples = _source().link_floor(1, 2)
    xs = np.linspace(96.0, 400.0, LINK_SAMPLES)
    assert samples.shape == (LINK_SAMPLES,)
    assert np.array_equal(samples, np.where(xs <= LEDGE_X, HIGH, 0.0))


def test_a_bot_on_the_strip_of_a_drop_stands_on_the_floor_below_not_in_the_air() -> None:
    region = region_around(_source(), 0, radius=1000.0)
    assert region is not None
    assert region.bounds is not None
    assert region.floors is not None
    degree = max(len(n) for n in region.neighbors)
    links = np.full((len(region.area_ids), degree), -1, np.int32)
    for a, near in enumerate(region.neighbors):
        links[a, : len(near)] = near
    ground: Any = SimpleNamespace(
        map_id=jnp.int32(0),
        bounds=jnp.asarray(region.bounds)[None],
        floors=jnp.asarray(region.floors)[None],
        centers=jnp.asarray(region.centers)[None],
        area_count=jnp.int32(len(region.area_ids)),
        links=jnp.asarray(links)[None],
        link_floors=jnp.asarray(region.link_floors)[None],
        half_width=jnp.float32(20.0),
        climb_link=None,
    )
    for x in (200.0, 250.0, 300.0):
        out = np.asarray(on_ground(ground, jnp.asarray([x, 0.0, 200.0])))
        assert out[2] == 0.0, (x, out)
    out = np.asarray(on_ground(ground, jnp.asarray([140.0, 0.0, 390.0])))
    assert out[2] == HIGH


# --- test_keepapart ---

DT = 0.1


def _push(*others: tuple[float, float, float], living: Any = True) -> np.ndarray[Any, Any]:
    at = jnp.zeros((1, 3))
    result = push_of(at, jnp.asarray(others), jnp.broadcast_to(jnp.asarray(living), (1, len(others))))
    return np.asarray(result)[0]


def test_the_push_is_fifty_units_a_second_away_from_the_teammates_within_reach() -> None:
    np.testing.assert_allclose(_push((40.0, 0.0, 0.0)), [-50.0, 0.0], atol=0.0001)
    np.testing.assert_allclose(_push((71.0, 0.0, 0.0)), [-50.0, 0.0], atol=0.0001)
    np.testing.assert_array_equal(_push((73.0, 0.0, 0.0)), [0.0, 0.0])
    np.testing.assert_array_equal(_push((40.0, 0.0, 0.0), living=False), [0.0, 0.0])
    both = _push((36.0, 0.0, 0.0), (0.0, 54.0, 0.0))
    np.testing.assert_allclose(both, [-50.0 * 2 / 5**0.5, -50.0 / 5**0.5], atol=0.001)


def _moved(goal: float | None, push: tuple[float, float]) -> tuple[Any, np.ndarray[Any, Any]]:
    walk_to = jnp.asarray([[goal or 0.0, 0.0, 0.0]])
    intents, to = pushed(
        idle_intents(1), jnp.zeros((1, 3)), walk_to, jnp.asarray([goal is not None]), jnp.asarray([push]), 200.0, DT
    )
    return (intents, np.asarray(to)[0])


def test_a_walking_bot_heads_aside_and_a_standing_one_drifts() -> None:
    intents, to = _moved(400.0, (0.0, PUSH))
    assert to[1] / to[0] == pytest.approx(0.25)
    assert not bool(intents.has_move_point[0])
    intents, _ = _moved(None, (0.0, PUSH))
    assert bool(intents.has_move_point[0])
    np.testing.assert_allclose(np.asarray(intents.move_point)[0], [0.0, PUSH * DT, 0.0], atol=1e-05)
    assert float(intents.speed[0]) == PUSH
    intents, to = _moved(400.0, (0.0, 0.0))
    np.testing.assert_array_equal(to, [400.0, 0.0, 0.0])
    assert not bool(intents.has_move_point[0])


@pytest.mark.parametrize("stock", [True, False])
def test_only_the_stock_bots_of_a_round_are_pushed(stock: bool) -> None:
    sim = corridor_map()
    build = stock_policies if stock else scripted_policies
    motor = on_motor(
        build(sim, attackers=_keepapart_ATTACK, defenders=_keepapart_DEFEND), (_keepapart_ATTACK, _keepapart_DEFEND)
    )
    hooks = (motor, JaxCheckpointRules(sim))
    JaxBatch(sim, spawn_agents(sim, 2, 2), seed=1, rounds=1, time_limit=5.0, hooks=hooks)
    if not stock:
        assert motor._stock_mates is None
        return
    mates = np.asarray(motor._stock_mates)
    np.testing.assert_array_equal(np.argwhere(mates), [[2, 3], [3, 2]])


# --- test_step_room ---

MAP = corridor_map()

_step_room_KINDS = STEP_ROOM // 4 + 4


class _Kind:
    """A hook whose number is a constant of its program, as the rules of an environment are."""

    def __init__(self, kind: int) -> None:
        self.kind = kind

    def trace_key(self) -> Hashable:
        return self.kind

    def setup(self, batch: JaxBatch) -> State:
        return {"sum": np.zeros(batch.alive.shape[0], np.int32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        return (core, {"sum": own["sum"] + self.kind})


def _play_every_kind() -> int:
    """Steps a new batch of each kind once, in turn; how many steps were traced for it."""
    before = step_traces()
    for kind in range(_step_room_KINDS):
        agents = [AgentSpec(_step_room_ATTACK, ((1,),)), AgentSpec(_step_room_DEFEND, ((10,),))]
        batch = JaxBatch(MAP, agents, seed=1, rounds=1, time_limit=60.0, hooks=(_Kind(kind),), ends_on_arrival=False)
        batch.step()
        assert int(np.asarray(batch.hook_state[0]["sum"])[0]) == kind
    return step_traces() - before


@pytest.fixture(autouse=True)
def _usual_room() -> Iterator[None]:
    clear_loop_cache()
    yield
    keep_steps(STEP_ROOM)
    clear_loop_cache()


def test_with_room_for_every_kind_a_second_pass_traces_nothing() -> None:
    keep_steps(2 * STEP_ROOM)
    assert STEP_ROOM < _play_every_kind() <= 2 * STEP_ROOM
    assert _play_every_kind() == 0


def test_without_that_room_a_second_pass_traces_every_step_again() -> None:
    assert _play_every_kind() == _play_every_kind() > STEP_ROOM


def test_less_room_drops_the_steps_past_it_at_once() -> None:
    keep_steps(2 * STEP_ROOM)
    every = _play_every_kind()
    keep_steps(1)
    assert _play_every_kind() == every


# --- test_trainer_falling ---


def _trainer(tmp_path: Path, *, falling: bool) -> Trainer:
    return Trainer(tmp_path, TrainConfig(stage="movement", exam_episodes=4, falling=falling))


def test_falling_is_off_by_default() -> None:
    assert TrainConfig().falling is False


@pytest.mark.parametrize("falling", [False, True])
def test_the_environment_and_the_network_input_follow_the_falling_switch(tmp_path: Path, falling: bool) -> None:
    trainer = _trainer(tmp_path, falling=falling)
    env = trainer._env(4)
    assert env.falling is falling
    _, obs = level0env.reset(jax.random.key(1), env)
    assert (obs.health is not None) is falling
    width = features(obs).shape[-1]
    assert width == FEATURES + (HEALTH_FEATURES if falling else 0)
    net = level0_net(trainer.config)
    params = initial_params(net, trainer.config)
    assert params["params"]["Dense_0"]["kernel"].shape[0] == width + rays.ray_features(trainer.config.rays)
    assert net.after_rays == (HEALTH_FEATURES if falling else 0)


def test_a_checkpoint_trained_without_falling_is_retrained_when_it_is_on() -> None:
    old = fingerprint.level0_fingerprint(TrainConfig())
    new = fingerprint.level0_fingerprint(TrainConfig(falling=True))
    verdict = fingerprint.compare(old, new)
    assert verdict.action == "retrain"
    assert "observation" in verdict.fields
    assert fingerprint.compare(old, fingerprint.level0_fingerprint(TrainConfig())).action == "ok"


# --- test_positionalexam_standing ---


def _positionalexam_standing_state(batch: int) -> level0env.Level0State:
    config = Level0Config(batch=batch, episode_seconds=2.0, min_areas=96, min_degree=12)
    return level0env.reset(jax.random.key(0), config)[0]


def _temp_bytes(batch: int) -> int:
    state = _positionalexam_standing_state(batch)
    points = state.motors.position[:, :1]
    compiled = jax.jit(positionalexam.standing).lower(state, points).compile()
    analysis = compiled.memory_analysis()
    assert analysis is not None
    return int(analysis.temp_size_in_bytes)


def test_the_nav_ground_check_uses_no_more_memory_for_a_bigger_batch() -> None:
    small, large = (_temp_bytes(positionalexam.NAV_GROUP), _temp_bytes(positionalexam.NAV_GROUP * 8))
    assert large < 2 * small


def test_standing_on_the_nav_ground_matches_the_ground_height_of_each_point() -> None:
    batch = positionalexam.NAV_GROUP * 2 + 5
    state = _positionalexam_standing_state(batch)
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
