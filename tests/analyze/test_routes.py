"""The routes analyzer on the checkpoint fixture and on small graphs built in code."""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import pytest

from mapgen.analyze import registered, write
from mapgen.analyze.routes import route_stages, shortest_route

FIXTURES = Path(__file__).parents[1] / "fixtures"
SPRINT = 220.0


def test_fixture_routes_match_hand_measured_lengths(tmp_path: Path) -> None:
    # Rooms A, B, C are 500 wide and joined by narrow doorway areas; the walk runs from a
    # room centre through the doorway area to the next room centre.
    # Stage 0: A (centre -512.5, 0) -> doorway area (-262.5, -25) -> B centre (0, 0).
    # Stage 1: B (0, 0) -> doorway (262.5, 0) -> C (512.5, 0).
    target = write(registered()["routes"], FIXTURES, "fixture_checkpoint", tmp_path)
    document = json.loads(target.read_bytes())
    assert document["schema"] == {"name": "routes", "version": 2}
    first, second = document["results"]["stages"]
    to_door = math.hypot(237.5, 25) + 12.5
    from_door = 12.5 + math.hypot(250, 25)
    assert first["attacker"]["length"] == pytest.approx(to_door + from_door, abs=1e-3)
    assert first["attacker"]["travel_time"] == pytest.approx((to_door + from_door) / SPRINT, abs=1e-3)
    assert second["attacker"]["length"] == pytest.approx(262.5 + 250.0, abs=1e-3)
    # The attackers of stage 1 start in B, the objective of stage 0.
    assert [first["attacker"]["areas"][0], first["attacker"]["areas"][-1]] == [2, 1]
    assert first["attacker"]["areas"][1] in (9, 10)
    assert second["attacker"]["areas"] == [1, 5, 3]
    assert len(second["attacker"]["polyline"]) == 3
    # Defenders spawn in the objective room in stage 0 and in room B in stage 1.
    assert first["defender"]["length"] == 0.0
    assert first["defender_lead"] == pytest.approx(first["attacker"]["travel_time"], abs=1e-3)
    assert second["defender"]["areas"] == [3]
    assert second["defender"]["length"] == 0.0
    assert target.read_bytes() == write(registered()["routes"], FIXTURES, "fixture_checkpoint", tmp_path).read_bytes()


def _graph() -> nx.DiGraph[int]:
    graph: nx.DiGraph[int] = nx.DiGraph()
    for node in range(1, 6):
        graph.add_node(node, position=(float(node), 0.0, 0.0))
    # The short way (1-2-5) is slow; the long way (3-4-5) is quick.
    for a, b, distance, time in ((1, 2, 10.0, 9.0), (2, 5, 10.0, 9.0), (3, 4, 30.0, 1.0), (4, 5, 30.0, 1.0)):
        graph.add_edge(a, b, distance=distance, time=time, kind="walk")
    return graph


def test_route_starts_at_the_nearest_source_and_ends_at_the_nearest_target() -> None:
    route = shortest_route(_graph(), [3, 1], [5, 2])
    assert route is not None
    assert route["areas"] == [1, 2]
    assert route["length"] == 10.0
    assert route["travel_time"] == 9.0


def test_route_is_by_distance_and_reports_the_time_along_that_path() -> None:
    route = shortest_route(_graph(), [1, 3], [5])
    assert route is not None
    assert route["areas"] == [1, 2, 5]
    assert route["travel_time"] == 18.0


def test_unreachable_or_empty_gives_no_route() -> None:
    assert shortest_route(_graph(), [5], [1]) is None
    assert shortest_route(_graph(), [], [1]) is None
    assert shortest_route(_graph(), [1], []) is None


def _stage(index: int, attacker_areas: list[int]) -> dict[str, object]:
    return {
        "stage": index,
        "objective": {"nav_areas": [5]},
        "attacker_spawn": {"name": f"spawnzone_{index}", "nav_areas": attacker_areas},
        "defender_spawn": {"name": "defend", "nav_areas": [5]},
    }


def test_spawn_that_cannot_reach_the_objective_is_a_problem_with_a_null_route() -> None:
    blocked, open_ = route_stages(_graph(), [_stage(0, [1, 2]), _stage(1, [5])])
    assert blocked["attacker"] is not None
    assert blocked["problems"] == []
    # Nothing leads out of area 5, so a spawn in area 3 can walk to it but area 5 cannot walk to area 1.
    stage = _stage(2, [5])
    stage["objective"] = {"nav_areas": [1]}
    unreachable = route_stages(_graph(), [stage])[0]
    assert unreachable["attacker"] is None
    assert unreachable["defender"] is None
    assert unreachable["defender_lead"] is None
    assert unreachable["problems"] == [
        "attacker spawn spawnzone_2 cannot reach the objective on the nav",
        "defender spawn defend cannot reach the objective on the nav",
    ]
    assert open_["problems"] == []


def test_stage_without_objective_or_spawn_has_no_problem() -> None:
    stage = _stage(0, [1])
    stage["objective"] = None
    stage["defender_spawn"] = None
    assert route_stages(_graph(), [stage])[0]["problems"] == []
