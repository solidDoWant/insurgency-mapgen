"""The route-choice cell of the level-1 exam: a safe drop is taken, a damaging one is avoided unless ordered."""

from __future__ import annotations

import json
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.hullfield import drop_damage
from mapgen.sim.jaxskills import FOLLOW_ROUTE
from mapgen.sim.level1env import ROUTE_WIDTH, Action, Level1Config, Level1Env, Observation
from mapgen.sim.level1exam import Task, scripted_benchmark
from mapgen.sim.level1policy import CompiledPolicy, Level1Policy
from mapgen.sim.level1route import DAMAGING_HEIGHT, DETOUR, GOAL, SAFE_HEIGHT, START, ledge_map, route_choice, rules
from mapgen.sim.settings import ROUND_SERVER

pytestmark = pytest.mark.xdist_group("level1trainer")

CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=64, episode_seconds=6.0, contract=True)


def _follow(route: Any, state: Any, obs: Observation, call: Any) -> tuple[Action, Any, Any]:
    shape = obs.alive.shape
    action = Action(
        jnp.full(shape, FOLLOW_ROUTE, jnp.int32),
        jnp.full(shape, GOAL, jnp.int32),
        jnp.zeros((*shape, 3), jnp.float32),
        jnp.broadcast_to(route, (*shape, ROUTE_WIDTH)),
        None,
        None,
    )
    return action, state, {}


class _WalkRound(CompiledPolicy):
    """Follows the route round the ledge, whatever the order says."""

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        route = np.full(ROUTE_WIDTH, -1, np.int32)
        route[: len(DETOUR) + 2] = (START, *DETOUR, GOAL)
        return _follow, route, {}


def _careful(env: Level1Env, task: Task) -> Level1Policy:
    """Walks round a drop that costs health, unless the order names a route."""
    drops = {a.id: a.center[2] for a in env.sim_map.areas}
    costly = float(drop_damage(drops[START] - drops[GOAL])) > 0.0
    if costly and not task.route:
        return _WalkRound()
    return scripted_benchmark(env, task)


def _always_drops(env: Level1Env, task: Task) -> Level1Policy:
    return scripted_benchmark(env, task)


def _always_walks(env: Level1Env, task: Task) -> Level1Policy:
    return _WalkRound()


def _cell(policy: object) -> dict[str, object]:
    return route_choice(policy, CONFIG, settings=ROUND_SERVER, games=64, seed=5)  # ty: ignore[invalid-argument-type]


def test_the_two_ledges_cost_what_the_engine_says() -> None:
    assert float(drop_damage(SAFE_HEIGHT)) == 0.0
    assert float(drop_damage(DAMAGING_HEIGHT)) == pytest.approx(100 * (np.sqrt(2 * 800 * 250) - 560) / 160)
    heights = {a.id: a.center[2] for a in ledge_map(DAMAGING_HEIGHT).areas}
    assert heights[START] - heights[GOAL] == DAMAGING_HEIGHT


def test_a_careful_policy_passes_every_rule_and_reports_the_ways_and_the_health_lost() -> None:
    cell = _cell(_careful)
    cases = cell["cases"]
    assert cell["rules"] == {
        "safe_drop_is_taken": True,
        "damaging_drop_is_avoided": True,
        "ordered_drop_is_taken": True,
    }
    assert cases["safe_drop"]["drop_share"] == 1.0  # ty: ignore[not-subscriptable]
    assert cases["safe_drop"]["fall_health_lost"] == 0.0  # ty: ignore[not-subscriptable]
    assert cases["damaging_drop"]["detour_share"] == 1.0  # ty: ignore[not-subscriptable]
    assert cases["damaging_drop"]["fall_health_lost"] == 0.0  # ty: ignore[not-subscriptable]
    assert cases["ordered_drop"]["drop_share"] == 1.0  # ty: ignore[not-subscriptable]
    assert cases["ordered_drop"]["fall_health_lost"] == pytest.approx(  # ty: ignore[not-subscriptable]
        float(drop_damage(DAMAGING_HEIGHT)), abs=1e-3
    )


def test_a_policy_that_always_takes_the_damaging_drop_fails_the_avoid_rule_only() -> None:
    cell = _cell(_always_drops)
    assert cell["rules"] == {
        "safe_drop_is_taken": True,
        "damaging_drop_is_avoided": False,
        "ordered_drop_is_taken": True,
    }
    assert cell["cases"]["damaging_drop"]["fall_health_lost"] > 0.0  # ty: ignore[not-subscriptable]


def test_a_policy_that_never_takes_a_drop_fails_the_safe_and_the_ordered_rules() -> None:
    cell = _cell(_always_walks)
    assert cell["rules"] == {
        "safe_drop_is_taken": False,
        "damaging_drop_is_avoided": True,
        "ordered_drop_is_taken": False,
    }


def test_the_rules_need_nine_rounds_in_ten_the_right_way() -> None:
    def cases(safe: float, avoid: float, ordered: float) -> dict[str, dict[str, float]]:
        return {
            "safe_drop": {"drop_share": safe},
            "damaging_drop": {"detour_share": avoid},
            "ordered_drop": {"drop_share": ordered},
        }

    assert all(rules(cases(0.9, 0.9, 0.9)).values())
    assert not rules(cases(0.89, 1.0, 1.0))["safe_drop_is_taken"]
    assert not rules(cases(1.0, 0.89, 1.0))["damaging_drop_is_avoided"]
    assert not rules(cases(1.0, 1.0, 0.89))["ordered_drop_is_taken"]


def test_the_cell_gives_the_same_bytes_twice() -> None:
    first, second = (json.dumps(_cell(_careful), sort_keys=True) for _ in range(2))
    assert first == second
