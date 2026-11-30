"""Spawn safety on graphs and meshes built in code, and on the checkpoint fixture."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

from mapgen.analyze import registered, write
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import ZoneSafety, measure_zone

FIXTURES = Path(__file__).parents[1] / "fixtures"


def corridor(count: int, step: float = 100.0) -> nx.DiGraph[int]:
    """Areas 1..count in a row along x, `step` apart, linked both ways."""
    graph: nx.DiGraph[int] = nx.DiGraph()
    for i in range(1, count + 1):
        graph.add_node(i, position=(step * i, 0.0, 0.0))
    for i in range(1, count):
        graph.add_edge(i, i + 1, distance=step)
        graph.add_edge(i + 1, i, distance=step)
    return graph


def wall_at(x: float) -> CollisionMesh:
    """A wall across the corridor at x, tall and wide."""
    vertices = [(x, -500, -500), (x, 500, -500), (x, 500, 500), (x, -500, 500)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


EMPTY = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def measure(mesh: CollisionMesh, blocked: set[int]) -> ZoneSafety:
    # Enemy spawns in area 1, the zone is area 5 with a spawn point on it.
    return measure_zone(
        mesh,
        corridor(5),
        enemy_areas=[1],
        zone_areas=[5],
        spawn_points=[(500.0, 0.0, 0.0)],
        blocked=blocked,
    )


def test_unblocked_zone_is_enemy_reachable_so_the_walk_is_zero() -> None:
    safety = measure(EMPTY, set())
    assert safety.walk is not None
    assert safety.walk.distance == 0.0
    assert safety.enemy_reachable == (1, 2, 3, 4, 5)


def test_block_zone_areas_are_not_enemy_reachable_and_cut_the_sightline_origin() -> None:
    safety = measure(EMPTY, {5})
    assert safety.enemy_reachable == (1, 2, 3, 4)
    # The walk still steps into the zone from the last open area.
    assert safety.walk is not None
    assert (safety.walk.from_area, safety.walk.to_area, safety.walk.distance) == (4, 5, 400.0)
    # Area 4 sits 100 units from the spawn point; area 5 is closer but blocked.
    assert safety.sightline is not None
    assert safety.sightline.distance == 100.0


def test_a_block_zone_that_seals_the_route_leaves_no_walk() -> None:
    safety = measure(EMPTY, {2, 3, 4, 5})
    assert safety.walk is None
    assert safety.enemy_reachable == (1,)


def test_wall_hides_the_spawn_point_and_open_gap_flags_it() -> None:
    hidden = measure(wall_at(450.0), {5})
    assert hidden.sightline is None
    assert hidden.walk is not None
    seen = measure(wall_at(150.0), {5})
    assert seen.sightline is not None
    assert seen.sightline.from_area == 4


def test_enemy_standing_in_the_zone_gives_a_zero_walk_from_no_area() -> None:
    walk = measure_zone(EMPTY, corridor(5), enemy_areas=[5], zone_areas=[5], spawn_points=[], blocked=set()).walk
    assert walk is not None
    assert (walk.distance, walk.from_area) == (0.0, None)


def test_checkpoint_fixture_reports_both_teams_per_stage_and_is_deterministic(tmp_path: Path) -> None:
    analyzer = registered()["spawn_safety"]
    target = write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path)
    assert target == tmp_path / "fixture_checkpoint" / "spawn_safety.json"
    document = json.loads(target.read_bytes())
    assert document["schema"] == {"name": "spawn_safety", "version": 2}
    first, second = document["results"]["stages"]
    defender = first["defender_spawn"]
    attacker = first["attacker_spawn"]
    assert defender["block_zones"] == ["bz_ins_1"]
    assert defender["blocked_areas"]
    assert attacker["block_zones"] == []
    assert attacker["blocked_areas"] == []
    # A slab-shaped block zone across the doorway still blocks the areas it touches.
    assert defender["enemy_reachable_area_count"] == 0
    assert defender["walk"] is None
    # Attackers have no block zones: the defenders stand in the zone (walk 0) and see a spawn point.
    assert attacker["walk"]["distance"] == 0.0
    assert attacker["seen_from_enemy_space"] is True
    assert second["defender_spawn"]["block_zones"] == ["bz_ins_2"]
    assert target.read_bytes() == write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path).read_bytes()
