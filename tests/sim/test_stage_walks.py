"""The simulator's walks in a stage leave out the areas the stage has lost, and an agent with no walk to its goal
heads for the objective, as the puppets do."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.support import new_batch

TEAM = 2
# A street of areas 1..5 along x, 200 units apart; area 3 is a bridge. The detour 6, 7 runs 400 units north
# of it, from area 2 to area 4. Area 9 is an island no edge reaches.
BRIDGE, OBJECTIVE, ISLAND = 3, 5, 9
_CENTERS = {
    1: (0.0, 0.0, 0.0),
    2: (200.0, 0.0, 0.0),
    3: (400.0, 0.0, 0.0),
    4: (600.0, 0.0, 0.0),
    5: (800.0, 0.0, 0.0),
    6: (200.0, 400.0, 0.0),
    7: (600.0, 400.0, 0.0),
    ISLAND: (800.0, 900.0, 0.0),
}
_PAIRS = ((1, 2), (2, 3), (3, 4), (4, 5), (2, 6), (6, 7), (7, 4))


def _area(area_id: int) -> SimArea:
    x, y, z = _CENTERS[area_id]
    corners = ((x - 50, y - 50, z), (x + 50, y - 50, z), (x + 50, y + 50, z), (x - 50, y + 50, z))
    return SimArea(area_id, (x, y, z), 0, corners, None)


def _map(broken: tuple[int, ...] = ()) -> SimMap:
    """The street with one stage whose objective is at area 5 and whose `broken_areas` are `broken`."""
    areas = tuple(_area(i) for i in sorted(_CENTERS))
    edges = tuple(
        SimEdge(s, t, math.dist(_CENTERS[s], _CENTERS[t]), math.dist(_CENTERS[s], _CENTERS[t]) / 200.0, "walk")
        for a, b in _PAIRS
        for s, t in ((a, b), (b, a))
    )
    stage = SimStage(
        0,
        SimObjective("cache", _CENTERS[OBJECTIVE], (OBJECTIVE,)),
        SimZone("attackers", TEAM, (_CENTERS[1],), (1,)),
        None,
        broken_areas=broken,
    )
    ids = sorted(_CENTERS)
    blind = visibility_matrix(ids, {})
    return SimMap("code_map", 2, areas, edges, blind, (stage,), ray_visibility=blind)


def _follow(sim: SimMap, first: np.ndarray, hops: np.ndarray, start: int) -> list[int]:
    """The areas a walk from `start` passes, by following the first edges of its row of the tables."""
    index = {a.id: i for i, a in enumerate(sim.areas)}
    area = start
    passed = [area]
    for _ in range(int(hops[index[start]])):
        area = sim.edges[int(first[index[area]])].target
        passed.append(area)
    return passed


def _walk(sim: SimMap, start: int, target: int) -> list[int]:
    """The areas a stage-0 walk from `start` to `target` passes."""
    first, hops = sim.stage_next_hops([target], 0)
    return _follow(sim, first[0], hops[0], start)


def _objective_walk(sim: SimMap, start: int) -> tuple[list[int], int]:
    """The areas the stage-0 walk from `start` toward the objective passes, and the area it ends in."""
    walks = sim.objective_walks(0)
    assert walks is not None
    first, hops, ends = walks
    end = sim.areas[int(ends[[a.id for a in sim.areas].index(start)])].id
    return _follow(sim, first, hops, start), end


def test_a_stage_s_walk_goes_round_the_areas_it_has_lost() -> None:
    assert _walk(_map(), 1, OBJECTIVE) == [1, 2, 3, 4, 5]
    assert _walk(_map(broken=(BRIDGE,)), 1, OBJECTIVE) == [1, 2, 6, 7, 4, 5]


def test_an_agent_on_a_lost_area_walks_off_it() -> None:
    assert _walk(_map(broken=(BRIDGE,)), BRIDGE, OBJECTIVE) == [3, 4, 5]


def test_a_lost_area_is_no_goal() -> None:
    _, hops = _map(broken=(BRIDGE,)).stage_next_hops([BRIDGE], 0)
    assert hops[0, 0] == -1


def test_the_walk_toward_the_objective_ends_at_the_reachable_area_nearest_to_it() -> None:
    assert _objective_walk(_map(), 1) == ([1, 2, 3, 4, 5], OBJECTIVE)
    assert _objective_walk(_map(broken=(BRIDGE,)), 1) == ([1, 2, 6, 7, 4, 5], OBJECTIVE)
    # From the island, nothing nearer can be reached: the walk stays there.
    assert _objective_walk(_map(), ISLAND) == ([ISLAND], ISLAND)


def test_a_stage_without_an_objective_has_no_walk_toward_it() -> None:
    sim = _map()
    sim = replace(sim, stages=(replace(sim.stages[0], objective=None),))
    assert sim.objective_walks(0) is None


def _go_to(area: int) -> Any:
    def go(obs: TeamObservations, state: Any, params: Any, key: jax.Array) -> tuple[TeamOrders, Any]:
        count = obs.alive.shape[0]
        orders = TeamOrders(
            move_area=jnp.full(count, area, jnp.int32),
            stance=jnp.zeros(count, jnp.int32),
            aim_agent=jnp.full(count, -1, jnp.int32),
            fire=jnp.zeros(count, bool),
        )
        return orders, state

    return go


def _visited(sim: SimMap, target: int) -> set[int]:
    teams = {TEAM: JaxTeam(_go_to(target), jnp.zeros, jnp.float32(0))}
    batch = new_batch(
        "jax",
        sim,
        [AgentSpec(team=TEAM, routes=((1,),))],
        seed=3,
        rounds=2,
        time_limit=12.0,
        ends_on_arrival=False,
        hooks=[JaxPolicies(sim, teams, [target])],
    )
    visited: set[int] = set()
    while not batch.finished:
        batch.step()
        visited |= {int(a) for a in np.asarray(batch.area_ids).ravel()}
    return visited


def test_simulated_agents_walk_round_the_areas_their_stage_has_lost() -> None:
    assert BRIDGE in _visited(_map(), OBJECTIVE)
    visited = _visited(_map(broken=(BRIDGE,)), OBJECTIVE)
    assert BRIDGE not in visited
    assert {6, 7, OBJECTIVE} <= visited


def test_a_simulated_agent_with_no_walk_to_its_goal_heads_for_the_objective() -> None:
    assert OBJECTIVE in _visited(_map(), ISLAND)
