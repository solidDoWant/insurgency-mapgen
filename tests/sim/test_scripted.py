"""The scripted policies on a map built in code with two routes."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.routes import waypoints
from mapgen.sim.scripted import ScriptedParams, stage_routes
from mapgen.sim.settings import EngagementParams
from tests.sim.support import on_motor, with_rays_like_nav

ATTACK, DEFEND = 2, 3


def _area(i: int, x0: float, y0: float, w: float = 100.0, h: float = 100.0) -> SimArea:
    corners = ((x0, y0, 0.0), (x0 + w, y0, 0.0), (x0 + w, y0 + h, 0.0), (x0, y0 + h, 0.0))
    return SimArea(i, (x0 + w / 2, y0 + h / 2, 0.0), 0, corners, None)


def two_route_map() -> SimMap:
    """A spawn area, an upper lane (2-4), a lower lane (5-7) and the objective area 8."""
    areas = [_area(1, 0, 0, 100, 200), _area(8, 400, 0, 100, 200)]
    areas += [_area(2 + k, 100 + 100 * k, 100) for k in range(3)] + [_area(5 + k, 100 + 100 * k, 0) for k in range(3)]
    links = [(1, 2), (2, 3), (3, 4), (4, 8), (1, 5), (5, 6), (6, 7), (7, 8)]
    edges = tuple(SimEdge(s, t, 100.0, 100 / 220, "walk") for a, b in links for s, t in ((a, b), (b, a)))
    ids = sorted(a.id for a in areas)
    stage = SimStage(
        0,
        SimObjective("capture_zone", (450.0, 100.0, 0.0), (8,)),
        SimZone("a", ATTACK, ((50.0, 100.0, 0.0),), (1,)),
        SimZone("d", DEFEND, ((450.0, 100.0, 0.0),), (8,)),
    )
    return with_rays_like_nav(
        SimMap(
            "two_routes", ATTACK, tuple(sorted(areas, key=lambda a: a.id)), edges, visibility_matrix(ids, {}), (stage,)
        )
    )


def play(
    sim: SimMap,
    params: ScriptedParams,
    rounds: int,
    *,
    seed: int = 7,
    limit: float = 120.0,
    defend_at: int = 8,
    engagement: EngagementParams | None = None,
) -> tuple[JaxBatch, JaxCheckpointRules, np.ndarray[Any, Any]]:
    """Six attackers and two defenders on the JAX core. The third result is the area of each agent after
    every tick: ticks x rounds x agents."""
    agents = [AgentSpec(ATTACK, ((1,),)) for _ in range(6)] + [AgentSpec(DEFEND, ((defend_at,),)) for _ in range(2)]
    rules = JaxCheckpointRules(sim)
    batch = JaxBatch(
        sim,
        agents,
        seed=seed,
        rounds=rounds,
        time_limit=limit,
        hooks=(
            on_motor(
                scripted_policies(sim, attackers=ATTACK, defenders=DEFEND, attack=params, defend=params),
                (ATTACK, DEFEND),
            ),
            JaxEngagement(["rifle"] * len(agents), engagement or EngagementParams()),
            rules,
        ),
        ends_on_arrival=False,
    )
    areas = []
    while not batch.finished:
        batch.step()
        areas.append(np.asarray(batch.area_ids))
    return batch, rules, np.stack(areas)


def test_the_stage_has_two_routes_that_share_no_area() -> None:
    routes = stage_routes(two_route_map(), 0)
    assert sorted(routes) == [(1, 2, 3, 4, 8), (1, 5, 6, 7, 8)]


def test_an_area_under_another_one_is_no_waypoint_before_the_last() -> None:
    """A bot at its centre is found in the area above, so it would never go on to the next waypoint."""
    flat = two_route_map()
    low = next(a for a in flat.areas if a.id == 4)
    above = replace(low, id=9, center=(*low.center[:2], 10.0), corners=tuple((x, y, 10.0) for x, y, _ in low.corners))
    covered = replace(flat, areas=(*flat.areas, above))
    assert waypoints(flat, (1, 2, 3, 4, 8)) == [1, 4, 8]
    assert waypoints(covered, (1, 2, 3, 4, 8)) == [1, 8]
    assert waypoints(covered, (1, 2, 3, 4)) == [1, 4]  # the last one stays: it is where the route goes


def _lanes_used(areas: np.ndarray[Any, Any]) -> set[str]:
    """The lanes the attackers walked in any round: the upper lane is areas 2 to 4, the lower one 5 to 7."""
    attackers = areas[:, :, :6]
    used = set()
    if np.isin(attackers, (2, 3, 4)).any():
        used.add("upper")
    if np.isin(attackers, (5, 6, 7)).any():
        used.add("lower")
    return used


def _first_walks(areas: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """`areas` with each attacker held in the spawn area 1 from its first respawn on. A defender in the objective area
    shoots the attackers that enter it, and an attacker that respawns may walk back by the other lane."""
    attackers = areas[:, :, :6]
    left = np.maximum.accumulate(attackers != 1, axis=0)
    respawned = np.maximum.accumulate(left & (attackers == 1), axis=0)
    return np.where(respawned, 1, attackers)


def test_attackers_use_both_routes_over_many_seeded_rounds() -> None:
    _, _, areas = play(two_route_map(), ScriptedParams(spread=1.0), rounds=30, limit=5.0)
    assert _lanes_used(areas) == {"upper", "lower"}


def test_zero_spread_sends_every_group_on_the_shortest_route() -> None:
    _, _, areas = play(two_route_map(), ScriptedParams(spread=0.0), rounds=20, limit=5.0)
    assert len(_lanes_used(_first_walks(areas))) == 1


def test_attackers_reach_and_capture_the_objective() -> None:
    batch, rules, _ = play(two_route_map(), ScriptedParams(), rounds=3, limit=200.0)
    rounds: Any = rules.document(batch)["rounds"]
    assert [r["outcome"] for r in rounds] == ["attackers_win"] * 3


def test_defenders_walk_to_positions_within_the_hold_radius_of_the_objective() -> None:
    # They start beside the attackers, so nobody hits: this is about where the defenders walk, not who wins the fight.
    harmless = EngagementParams(base_rate=(("rifle", 0.0),))
    hold = ScriptedParams(hold_radius=150.0)
    batch, _, _ = play(two_route_map(), hold, rounds=6, limit=60.0, defend_at=1, engagement=harmless)
    assert np.asarray(batch.alive).all()
    positions = np.asarray(batch.positions)
    for r in range(6):
        for a in (6, 7):
            assert math.dist(tuple(positions[r, a]), (450.0, 100.0, 0.0)) <= 150.0 + 50.0


def test_the_same_seed_gives_identical_positions() -> None:
    first, _, _ = play(two_route_map(), ScriptedParams(), rounds=4, limit=30.0)
    second, _, _ = play(two_route_map(), ScriptedParams(), rounds=4, limit=30.0)
    assert np.asarray(first.positions).tobytes() == np.asarray(second.positions).tobytes()
