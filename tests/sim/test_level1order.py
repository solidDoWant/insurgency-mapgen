"""Level 1's order from above: the goal and utility rows its observation reads with the contract switch on."""

from __future__ import annotations

import itertools
from typing import Any

import jax
import networkx as nx
import numpy as np
import pytest

from mapgen.sim import level1held, level1order
from mapgen.sim.areafeatures import FEATURES, AreaFeatures
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level1areas import area_tables
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Level1Config,
    Level1Env,
    Level1EnvError,
    scripted_commands,
)
from mapgen.sim.level1exam import Task, give_orders, group_inputs, task_order
from mapgen.sim.level1order import (
    GOALS,
    ROUTE_REJOIN,
    UTILITY_KINDS,
    WAYPOINTS,
    GoalOrder,
    HeldOrder,
    OrderError,
    hold_order,
    shortest_path,
)
from mapgen.sim.level1run import settings_of
from mapgen.sim.level1setupvalue import setup_inputs
from mapgen.sim.ordercontract import (
    GOAL_HOLD,
    GOAL_KINDS,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_NAMES,
    GOAL_NONE,
    GOAL_TAKE,
    UTILITY_FLASH,
    UTILITY_FRAG,
    UTILITY_LAUNCHER,
    UTILITY_NAMES,
    UTILITY_NONE,
    UTILITY_SMOKE,
)
from mapgen.sim.policy import TeamOrders
from tests.sim import orders_by_hand
from tests.sim.test_level1env import _config, _goto, _region_map, _tables

# A straight route of six areas along x, 200 units apart, and two areas off it: 7 lies 600 units off the route and
# leads back to area 3 through area 8.
CENTERS = {
    1: (0.0, 0.0, 0.0),
    2: (200.0, 0.0, 0.0),
    3: (400.0, 0.0, 0.0),
    4: (600.0, 0.0, 0.0),
    5: (800.0, 0.0, 0.0),
    6: (1000.0, 0.0, 0.0),
    7: (300.0, 600.0, 0.0),
    8: (400.0, 300.0, 0.0),
}
LINKS = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (8, 3), (7, 1)]
ONE_HOT = {"move": [1, 0, 0, 0], "take": [0, 1, 0, 0], "hold": [0, 0, 1, 0], "leave": [0, 0, 0, 1]}


def _graph() -> nx.DiGraph[int]:
    graph: nx.DiGraph[int] = nx.DiGraph()
    for a, b in LINKS:
        d = float(np.linalg.norm(np.subtract(CENTERS[a], CENTERS[b])))
        graph.add_edge(a, b, distance=d)
        graph.add_edge(b, a, distance=d)
    return graph


def _cache(centers: dict[int, Any], graph: nx.DiGraph[int]) -> AreaFeatures:
    ids = tuple(sorted(centers))
    size = len(ids)
    places = np.array([centers[a] for a in ids], np.float64)
    return AreaFeatures(
        ids, places, np.zeros((size, len(FEATURES)), np.float32), graph, np.arange(size), np.zeros((size, size), bool)
    )


def _rows_of(ids: tuple[int, ...]) -> Any:
    return lambda asked: np.where(np.isin(asked, ids), np.searchsorted(ids, asked), -1)


def _waypoints(route: tuple[int, ...], position: tuple[float, float, float], area: int) -> tuple[int, ...]:
    cache = _cache(CENTERS, _graph())
    row = _rows_of(tuple(cache.ids))
    held = level1held.held_rows([[HeldOrder(GoalOrder("take", route[-1], route=route), route, 0.0)]], row)
    ahead = level1held.waypoints_ahead(
        area_tables(cache, 4, WAYPOINTS), held, np.asarray([[position]], np.float32), row(np.array([[area]]))
    )
    return tuple(cache.ids[int(k)] for k in ahead[0, 0])


def test_the_rows_of_many_bots_are_those_of_each_bot_by_hand() -> None:
    """Random maps, orders and places: the compiled rows against the same rules bot by bot in Python. The lengths of
    the links are drawn, so no two paths are equally long."""
    rng, rounds, bots = np.random.default_rng(5), 4, 6
    off_route = 0
    for _ in range(6):
        ids = sorted(int(a) for a in rng.choice(999, 40, replace=False))
        centers = {a: np.round(rng.uniform(-1500.0, 1500.0, 3)) for a in ids}
        graph: nx.DiGraph[int] = nx.DiGraph()
        graph.add_nodes_from(ids)
        for a in ids:
            for b in rng.choice(ids, 3):
                if a != b:
                    graph.add_edge(a, int(b), distance=float(rng.uniform(50.0, 900.0)))
        cache, row = _cache(centers, graph), _rows_of(tuple(ids))
        area = rng.choice(ids, (rounds, bots))
        held: list[list[HeldOrder | None]] = []
        for r in range(rounds):
            line: list[HeldOrder | None] = [None]
            for i in range(1, bots):
                goal, throw, *some = (int(a) for a in rng.choice(ids, 6))
                order = GoalOrder(
                    None if i == 1 else GOALS[int(rng.integers(len(GOALS)))],
                    goal,
                    float(rng.random()),
                    tuple(some) if i % 2 else (),
                    (1.0, 2.0, 3.0) if i == 2 else None,
                    None if i == 3 else UTILITY_KINDS[int(rng.integers(len(UTILITY_KINDS)))],
                    throw,
                )
                line.append(hold_order(order, int(area[r, i]), int(rng.integers(9)) * TICK, graph))
            held.append(line)
        near = np.array([[centers[int(a)] for a in line] for line in area])
        position = np.round(near + rng.uniform(-400.0, 400.0, near.shape)).astype(np.float32)
        tables = area_tables(cache, 4, WAYPOINTS)
        rows = level1held.held_rows(held, row)
        ahead = level1held.waypoints_ahead(tables, rows, position, row(area))
        got = level1held.order_rows(tables, rows, position, ahead, 20)
        want = orders_by_hand.order_rows(held, position, area, 20 * TICK, centers=centers, graph=graph)
        assert got.keys() == want.keys()
        for name, value in want.items():
            np.testing.assert_allclose(np.asarray(got[name]), value, atol=1e-3, err_msg=name)
        for r, i in np.ndindex(rounds, bots):
            h = held[r][i]
            if h is not None and h.route:
                points = np.array([centers[a] for a in h.route])
                off_route += orders_by_hand._nearest_on_route(position[r, i], points)[1] > ROUTE_REJOIN
    assert off_route > 10


def test_the_waypoints_are_the_next_three_route_areas_ahead_of_the_bot() -> None:
    assert _waypoints((1, 2, 3, 4, 5, 6), (0.0, 0.0, 0.0), 1) == (2, 3, 4)
    assert _waypoints((1, 2, 3, 4, 5, 6), (300.0, 40.0, 0.0), 2) == (3, 4, 5)


def test_with_fewer_than_three_waypoints_left_the_last_one_repeats() -> None:
    assert _waypoints((1, 2, 3, 4, 5, 6), (900.0, 0.0, 0.0), 5) == (6, 6, 6)
    assert _waypoints((1, 2, 3, 4, 5, 6), (700.0, 0.0, 0.0), 4) == (5, 6, 6)


def test_within_the_rejoin_distance_the_waypoints_stay_on_the_route() -> None:
    # 511 units off the segment from area 2 to area 3.
    assert _waypoints((1, 2, 3, 4, 5, 6), (300.0, 511.0, 0.0), 7) == (3, 4, 5)


def test_beyond_the_rejoin_distance_the_waypoints_lead_back_by_the_shortest_path() -> None:
    # 513 units off: the shortest path from area 7 to the route's next waypoint (area 3) runs through area 8.
    assert _waypoints((1, 2, 3, 4, 5, 6), (300.0, 513.0, 0.0), 7) == (8, 3, 4)


def test_an_order_without_a_route_follows_the_shortest_path_from_the_bot_area_when_it_arrives() -> None:
    held = hold_order(GoalOrder("move", 5), 7, 12.0, _graph())
    assert held.route == (7, 8, 3, 4, 5)
    assert held.arrived == 12.0


def test_an_order_route_is_kept_and_ends_in_the_goal_area() -> None:
    assert hold_order(GoalOrder("take", 6, route=(1, 2, 3)), 7, 0.0, _graph()).route == (1, 2, 3, 6)
    assert hold_order(GoalOrder("take", 6, route=(4, 5, 6)), 7, 0.0, _graph()).route == (4, 5, 6)


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "clear"},
        {"kind": "move", "urgency": 1.5},
        {"kind": "move", "urgency": -0.1},
        {"kind": "move", "utility_kind": "rocket"},
    ],
)
def test_an_order_outside_the_contract_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(OrderError):
        GoalOrder(**bad)


def _env(**kw: Any) -> Level1Env:
    return Level1Env(_region_map(), _config(0, contract=True, **kw), 3, explosive_tables=_tables())


def _bot(env: Level1Env) -> tuple[int, np.ndarray[Any, Any]]:
    obs = env.observation()
    return int(np.asarray(obs.area)[0, 0]), np.asarray(obs.position)[0, 0].astype(np.float64)


def _center(env: Level1Env, area: int) -> np.ndarray[Any, Any]:
    return np.asarray(next(a.center for a in env.sim_map.areas if a.id == area), np.float64)


def _goal_two_links_away(env: Level1Env, start: int) -> tuple[int, int]:
    """An area X whose shortest path from `start` has exactly one area between, and that area."""
    graph = env.sim_map.graph()
    for x in sorted(graph.nodes):
        path = shortest_path(graph, start, x)
        if len(path) == 3:
            return x, path[1]
    raise AssertionError("the fixture has no area two links from the bot")


def _route_start(env: Level1Env, start: int, goal: int) -> int:
    """An area next to `start` and near enough that a bot there is on a route from that area: only the rest of the
    route lies ahead of it."""
    here = _center(env, start)
    for x in sorted(env.sim_map.graph().successors(start)):
        if x != goal and np.linalg.norm(_center(env, x) - here) < ROUTE_REJOIN:
            return x
    raise AssertionError("the fixture has no area near the bot")


@pytest.mark.parametrize(
    ("kind", "urgency", "with_route", "with_watch"),
    list(itertools.product(("move", "take", "hold", "leave"), (0.0, 1.0), (False, True), (False, True))),
)
def test_the_observation_holds_exactly_the_order(kind: str, urgency: float, with_route: bool, with_watch: bool) -> None:
    env = _env()
    area, here = _bot(env)
    goal, middle = _goal_two_links_away(env, area)
    watch = (here[0] + 100.0, here[1] - 50.0, here[2] + 10.0) if with_watch else None
    if with_route:
        # The bot is nearest to the first point of its route, so only X lies ahead.
        order = GoalOrder(kind, goal, urgency, route=(_route_start(env, area, goal), goal), watch=watch)
        expected_waypoints = (goal, goal, goal)
    else:
        order = GoalOrder(kind, goal, urgency, watch=watch)
        expected_waypoints = (middle, goal, goal)
    env.set_order(order)
    obs = env.observation()
    assert np.asarray(obs.order_kind)[0, 0].tolist() == ONE_HOT[kind]
    np.testing.assert_allclose(np.asarray(obs.order_center)[0, 0], _center(env, goal) - here, atol=1e-3)
    assert float(np.asarray(obs.order_urgency)[0, 0]) == urgency
    want = np.stack([_center(env, a) - here for a in expected_waypoints])
    np.testing.assert_allclose(np.asarray(obs.order_waypoints)[0, 0], want, atol=1e-3)
    if with_watch:
        assert float(np.asarray(obs.has_watch)[0, 0]) == 1.0
        np.testing.assert_allclose(np.asarray(obs.watch_point)[0, 0], [100.0, -50.0, 10.0], atol=1e-3)
    else:
        assert float(np.asarray(obs.has_watch)[0, 0]) == 0.0
        assert not np.asarray(obs.watch_point)[0, 0].any()
    assert not np.asarray(obs.utility_kind).any()


def test_the_utility_row_and_the_order_age() -> None:
    env = _env()
    area, _ = _bot(env)
    env.set_order(GoalOrder("hold", area, 0.5, utility_kind="smoke", utility_area=area))
    env.step(_goto(env, area))
    env.step(_goto(env, area))
    obs = env.observation()
    _, now = _bot(env)
    assert np.asarray(obs.utility_kind)[0, 0].tolist() == [name == "smoke" for name in UTILITY_NAMES[1:]]
    np.testing.assert_allclose(np.asarray(obs.utility_center)[0, 0], _center(env, area) - now, atol=1e-3)
    assert np.asarray(obs.order_age)[0, 0] == pytest.approx(0.2, abs=1e-6)
    assert np.asarray(obs.utility_age)[0, 0] == pytest.approx(0.2, abs=1e-6)


def test_before_any_order_the_rows_are_zero() -> None:
    obs = _env().observation()
    for name in ("order_kind", "order_center", "order_urgency", "order_waypoints", "has_watch", "utility_kind"):
        assert not np.asarray(getattr(obs, name)).any(), name


def test_level_0_gets_no_urgency_with_the_contract_on() -> None:
    seen: list[Any] = []

    def level0(intents: IntentArrays) -> TeamOrders:
        jax.debug.callback(lambda u: seen.append(None if u is None else np.asarray(u).copy()), intents.urgency)
        return scripted_commands(intents)

    env = Level1Env(_region_map(), _config(0, contract=True), 3, explosive_tables=_tables(), commands=level0)
    area, _ = _bot(env)
    env.set_order(GoalOrder("take", area, 1.0))
    env.step(_goto(env, area))
    assert seen
    assert all(u is None for u in seen)


def test_the_contract_has_no_urgency_head() -> None:
    with pytest.raises(Level1EnvError):
        _config(0, contract=True, urgency=True)


def test_an_order_needs_the_contract_and_a_known_area() -> None:
    off = Level1Env(_region_map(), _config(0), 3, explosive_tables=_tables())
    with pytest.raises(Level1EnvError):
        off.set_order(GoalOrder("move", min(a.id for a in off.sim_map.areas)))
    with pytest.raises(OrderError):
        _env().set_order(GoalOrder("move", -5))


def test_a_task_sampled_urgency_is_uniform_on_zero_to_one_and_reproducible() -> None:
    task = Task("take", 3)
    draws = [task_order(task, seed, 0).urgency for seed in range(400)]
    assert draws == [task_order(task, seed, 0).urgency for seed in range(400)]
    assert all(0.0 <= u <= 1.0 for u in draws)
    # Uniform on [0, 1]: each quarter holds about a quarter of 400 draws, never all of them.
    quarters = np.histogram(draws, bins=4, range=(0.0, 1.0))[0]
    assert all(60 <= q <= 140 for q in quarters), quarters
    assert task_order(task, 7, 0).urgency != task_order(task, 7, 1).urgency
    stream = np.random.default_rng(np.random.SeedSequence([7, level1order.URGENCY_STREAM, 1]))
    assert task_order(task, 7, 1).urgency == stream.uniform(0.0, 1.0)


def test_a_task_fixed_urgency_is_kept() -> None:
    assert task_order(Task("take", 3, urgency=0.0), 7, 0).urgency == 0.0
    assert task_order(Task("take", 3, urgency=1.0), 7, 1).urgency == 1.0


def test_the_exam_gives_each_team_the_order_of_its_task() -> None:
    env = _env()
    area, _ = _bot(env)
    give_orders(env, (Task("take", area, urgency=1.0), Task("hold", area, urgency=0.0)), 3)
    assert np.asarray(env.observation(LEARNER_TEAM).order_kind)[0, 0].tolist() == ONE_HOT["take"]
    assert np.asarray(env.observation(OPPONENT_TEAM).order_kind)[0, 0].tolist() == ONE_HOT["hold"]
    assert float(np.asarray(env.observation(LEARNER_TEAM).order_urgency)[0, 0]) == 1.0


def test_an_ordered_run_gives_the_same_bytes_twice() -> None:
    def run() -> bytes:
        env = _env()
        area, _ = _bot(env)
        give_orders(env, (Task("take", area), Task("hold", area)), 3)
        env.step(_goto(env, area))
        return b"".join(np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(env.observation()))

    assert run() == run()


@pytest.mark.parametrize("urgency", [0.0, 0.25, 1.0])
def test_a_stage_with_a_fixed_urgency_builds_its_tasks_with_it(urgency: float) -> None:
    config = Level1Config(task_urgency=urgency)
    _, tasks, _ = group_inputs([_region_map()], config, 0, 5)
    assert [t.urgency for t in tasks] == [urgency, urgency]
    _, tasks, _ = setup_inputs([_region_map()], config, 1, 5)
    assert [t.urgency for t in tasks] == [urgency, urgency]
    assert settings_of({"kit_stats": True, "task_urgency": urgency})[0].task_urgency == urgency


def test_a_stage_without_a_fixed_urgency_samples_it() -> None:
    _, tasks, _ = group_inputs([_region_map()], Level1Config(), 0, 5)
    assert [t.urgency for t in tasks] == ["sample", "sample"]


@pytest.mark.parametrize("urgency", [-0.01, 1.01])
def test_a_stage_urgency_outside_zero_to_one_is_refused(urgency: float) -> None:
    with pytest.raises(Level1EnvError, match="task_urgency"):
        Level1Config(task_urgency=urgency)


def test_the_order_names_follow_the_shared_kind_numbers() -> None:
    names = {GOAL_MOVE: "move", GOAL_TAKE: "take", GOAL_HOLD: "hold", GOAL_LEAVE: "leave"}
    assert {kind: GOAL_NAMES[kind] for kind in names} == names
    assert GOAL_NAMES[GOAL_NONE] == "none"
    utilities = {
        UTILITY_FRAG: "frag",
        UTILITY_SMOKE: "smoke",
        UTILITY_LAUNCHER: "launcher",
        UTILITY_FLASH: "flash",
        UTILITY_NONE: "none",
    }
    assert {kind: UTILITY_NAMES[kind] for kind in utilities} == utilities
    assert len(GOAL_NAMES) == GOAL_KINDS
