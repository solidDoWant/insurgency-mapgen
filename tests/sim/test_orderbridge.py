"""One per-bot order type: what level 2 writes reaches the named bot in level 1 unchanged."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import explosive_use
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1order import GOALS, UTILITY_KINDS, GoalOrder, OrderError
from mapgen.sim.level2env import POSTURE_NONE, AreaCenters, Orders, area_centers
from mapgen.sim.orderbridge import goal_orders_of, stage_routes
from mapgen.sim.ordercontract import (
    GOAL_HOLD,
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
from tests.sim.test_level1env import _env


def _orders(goal: list[int], area: list[int], utility: list[int], utility_area: list[int], **more: list[Any]) -> Orders:
    n = len(goal)
    return Orders(
        jnp.arange(n, dtype=jnp.int32),
        jnp.asarray(area, jnp.int32),
        jnp.asarray(more.get("route", [-1] * n), jnp.int32),
        jnp.full(n, POSTURE_NONE, jnp.int32),
        jnp.zeros(n, jnp.float32),
        jnp.full(n, -1, jnp.int32),
        jnp.asarray(utility, jnp.int32),
        jnp.asarray(utility_area, jnp.int32),
        goal_kind=jnp.asarray(goal, jnp.int32),
        urgency=jnp.asarray(more.get("urgency", [0.5] * n), jnp.float32),
        watch_group=jnp.full(n, -1, jnp.int32),
        watch_area=jnp.asarray(more.get("watch_area", [-1] * n), jnp.int32),
    )


def test_one_utility_list_serves_both_levels_in_the_numbers_level_2_writes() -> None:
    assert UTILITY_NAMES[UTILITY_NONE] == "none"
    assert UTILITY_NAMES[1:] == explosive_use.KINDS
    assert (UTILITY_FRAG, UTILITY_SMOKE, UTILITY_LAUNCHER, UTILITY_FLASH) == (1, 2, 3, 4)
    assert UTILITY_KINDS == explosive_use.KINDS


def _env_and_centres() -> tuple[Level1Env, AreaCenters]:
    env = _env(1, contract=True, area_rows=6)
    return env, area_centers(env.sim_map)


def test_a_level_2_order_reaches_the_named_bot_in_level_1_unchanged() -> None:
    env, where = _env_and_centres()
    assert env.learners >= 2
    ids = sorted(a.id for a in env.sim_map.areas)
    n = env.learners
    goal = [GOAL_TAKE, GOAL_HOLD, GOAL_MOVE, GOAL_NONE, GOAL_TAKE][:n]
    area = [ids[(3 * k + 1) % len(ids)] for k in range(n)]
    utility = [UTILITY_SMOKE, UTILITY_LAUNCHER, UTILITY_NONE, UTILITY_FLASH, UTILITY_FRAG][:n]
    uarea = [ids[(5 * k + 2) % len(ids)] for k in range(n)]
    urgency = [0.0, 0.5, 1.0, 0.5, 0.0][:n]
    watch = [ids[(k + 4) % len(ids)] for k in range(n)]
    route = [0] + [-1] * (n - 1)
    orders = _orders(goal, area, utility, uarea, urgency=urgency, watch_area=watch, route=route)
    routes = [(area[0],)]
    given = goal_orders_of(orders, routes, where)
    for k in range(n):
        assert given[k].kind == (None if goal[k] == GOAL_NONE else GOAL_NAMES[goal[k]])
        assert given[k].utility_kind == (None if utility[k] == UTILITY_NONE else UTILITY_NAMES[utility[k]])
    env.set_order(given)
    obs = env.observation()
    centers = {a.id: np.asarray(a.center, np.float64) for a in env.sim_map.areas}
    here = np.asarray(obs.position, np.float64)
    kind = np.asarray(obs.order_kind)
    utility_kind = np.asarray(obs.utility_kind)
    for k in range(n):
        for r in range(env.config.rounds):
            if goal[k] == GOAL_NONE:
                assert not kind[r, k].any()
            else:
                assert GOALS[int(kind[r, k].argmax())] == GOAL_NAMES[goal[k]]
                assert np.allclose(np.asarray(obs.order_center)[r, k], centers[area[k]] - here[r, k], atol=1e-3)
                assert float(np.asarray(obs.order_urgency)[r, k]) == pytest.approx(urgency[k])
            assert np.allclose(np.asarray(obs.watch_point)[r, k], centers[watch[k]] - here[r, k], atol=1e-3)
            if utility[k] == UTILITY_NONE:
                assert not utility_kind[r, k].any()
            else:
                assert utility_kind[r, k].argmax() == utility[k] - 1
                assert np.allclose(np.asarray(obs.utility_center)[r, k], centers[uarea[k]] - here[r, k], atol=1e-3)


def test_each_bot_holds_its_own_utility_order() -> None:
    env, _ = _env_and_centres()
    ids = sorted(a.id for a in env.sim_map.areas)
    n = env.learners
    kinds = [UTILITY_KINDS[k % len(UTILITY_KINDS)] for k in range(n)]
    env.set_order([GoalOrder(None, utility_kind=kind, utility_area=ids[0]) for kind in kinds])
    assert env.has_utility_order().all()
    got = np.asarray(env.observation().utility_kind).argmax(-1)
    assert got[0].tolist() == [UTILITY_KINDS.index(k) for k in kinds]
    env.set_order([GoalOrder(None)] + [GoalOrder(None, utility_kind="frag", utility_area=ids[0])] * (n - 1))
    assert env.has_utility_order()[:, 0].tolist() == [False] * env.config.rounds
    assert env.has_utility_order()[:, 1:].all()


def test_orders_that_fit_no_shape_are_refused() -> None:
    env, _ = _env_and_centres()
    with pytest.raises(OrderError, match="orders must be"):
        env.set_order([GoalOrder(None)] * (env.learners + 1))


def test_a_stage_route_table_gives_each_route_without_its_padding() -> None:
    tables = AttackTables(
        waypoints=np.asarray(
            [[[5, 6, 7, -1], [8, -1, -1, -1], [-1, -1, -1, -1]], [[1, 2, -1, -1], [3, 4, 9, -1], [-1] * 4]]
        ),
        lengths=np.asarray([[3, 1, 0], [2, 3, 0]]),
        zone=np.zeros((2, 1), np.int32),
        zone_counts=np.zeros(2, np.int32),
    )
    assert stage_routes(tables, 0) == [(5, 6, 7), (8,), ()]
    assert stage_routes(tables, 1) == [(1, 2), (3, 4, 9), ()]
