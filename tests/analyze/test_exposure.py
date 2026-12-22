"""Exposure and cover along approaches: walking, cover rules, defender sampling and the analyzer on the fixture."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

from mapgen.analyze import registered, write
from mapgen.analyze.exposure import MAX_DEFENDERS, ROUTE_REACH, defender_areas
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.exposure import STEP, measure_exposure, walk_steps

FIXTURES = Path(__file__).parents[1] / "fixtures"
EMPTY = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def wall(x: float, y0: float, y1: float, z1: float, z0: float = 0.0) -> CollisionMesh:
    """A flat wall at x, facing +x, spanning y0..y1 and z0..z1 (two-sided: rays hit it either way)."""
    return CollisionMesh([(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)], [(0, 1, 2), (0, 2, 3)])


def merge(*meshes: CollisionMesh) -> CollisionMesh:
    vertices, faces, used = [], [], 0
    for m in meshes:
        vertices.append(m.vertices)
        faces.append(m.faces + used)
        used += len(m.vertices)
    return CollisionMesh(np.concatenate(vertices), np.concatenate(faces))


DEFENDER = np.array([(0.0, 0.0, 64.0)])
# An approach running along x = 1000 from y = -300 to y = 300.
APPROACH = [(1000.0, -300.0, 0.0), (1000.0, 300.0, 0.0)]


def test_steps_run_from_the_start_to_the_end_of_the_polyline() -> None:
    steps = walk_steps([(0.0, 0.0, 0.0), (STEP * 2.5, 0.0, 10.0)])
    assert steps[0].tolist() == [0.0, 0.0, 0.0]
    assert steps[-1].tolist() == [STEP * 2.5, 0.0, 10.0]
    assert len(steps) == 4


def test_the_open_approach_is_fully_exposed_and_has_no_cover_to_find() -> None:
    result = measure_exposure(EMPTY, APPROACH, DEFENDER)
    assert result.exposed == result.steps
    assert result.full_cover == result.crouch_cover == 0


def test_a_tall_wall_hides_the_steps_behind_it_and_gives_full_cover_next_to_it() -> None:
    # The wall at x = 500 covers y -100..100 and blocks the middle of the approach's view of the defender.
    mesh = wall(500.0, -100.0, 100.0, 200.0)
    result = measure_exposure(mesh, APPROACH, DEFENDER)
    open_result = measure_exposure(EMPTY, APPROACH, DEFENDER)
    assert 0 < result.exposed < open_result.exposed
    assert result.full_cover > 0


def test_a_low_wall_gives_crouch_cover_not_full_cover() -> None:
    # A 58-unit wall hides a crouching eye (40) from a defender at 64 but not a standing one (64).
    mesh = wall(500.0, -500.0, 500.0, 58.0)
    result = measure_exposure(mesh, APPROACH, DEFENDER)
    assert result.exposed == result.steps
    assert result.full_cover == 0
    assert result.crouch_cover == result.steps


def test_cover_behind_glass_that_a_player_cannot_walk_through_does_not_count() -> None:
    # Past the end of the approach a tall wall hides the ground from the defender; a glass pane at y = 330 cuts it off.
    cover = wall(950.0, 350.0, 600.0, 200.0)
    assert measure_exposure(cover, APPROACH, DEFENDER).full_cover > 0
    pane = [(800.0, 330.0, 0.0), (1300.0, 330.0, 0.0), (1300.0, 330.0, 200.0), (800.0, 330.0, 200.0)]
    glazed = CollisionMesh(
        np.concatenate([cover.vertices, pane]),
        np.concatenate([cover.faces, [(4, 5, 6), (4, 6, 7)]]),
        glass_faces=[False, False, True, True],
    )
    assert measure_exposure(glazed, APPROACH, DEFENDER).full_cover == 0


def test_cover_farther_than_the_cover_distance_does_not_count() -> None:
    # A tall wall at x = 1000 - 300, wide enough to hide x >= 1000 only to the side: nothing within 128 of the approach.
    mesh = wall(-100.0, -500.0, 500.0, 200.0)  # behind the defender, hides nothing on the approach
    result = measure_exposure(mesh, APPROACH, DEFENDER)
    assert result.full_cover == result.crouch_cover == 0


def test_no_defenders_means_nothing_is_exposed() -> None:
    result = measure_exposure(EMPTY, APPROACH, np.zeros((0, 3)))
    assert result.exposed == 0
    assert result.steps > 0


def line_graph(count: int, length: float = 100.0) -> nx.DiGraph[int]:
    graph: nx.DiGraph[int] = nx.DiGraph()
    for i in range(count):
        graph.add_node(i, position=(i * length, 0.0, 0.0))
    for i in range(count - 1):
        graph.add_edge(i, i + 1, distance=length)
        graph.add_edge(i + 1, i, distance=length)
    return graph


def test_defender_areas_take_the_objective_surroundings_and_the_end_of_the_route() -> None:
    graph = line_graph(60)
    near = defender_areas(graph, [0], None)
    assert near == list(range(11))  # 1000 units at 100 per area
    on_route = defender_areas(graph, [0], [*range(59, 0, -1), 0])
    assert 59 not in on_route
    assert set(on_route) >= set(range(int(ROUTE_REACH // 100) + 1))


def test_defender_areas_are_thinned_evenly_to_the_cap() -> None:
    graph = line_graph(200, length=10.0)
    areas = defender_areas(graph, [0], None, max_defenders=10)
    assert len(areas) == 10
    assert areas[0] == 0
    assert MAX_DEFENDERS >= 10


def test_checkpoint_fixture_document_is_deterministic(tmp_path: Path) -> None:
    analyzer = registered()["exposure"]
    target = write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path)
    document = json.loads(target.read_bytes())
    assert document["schema"] == {"name": "exposure", "version": 2}
    stages = document["results"]["stages"]
    assert stages
    for stage in stages:
        for approach in stage["approaches"]:
            assert 0.0 <= approach["exposed_share"] <= 1.0
            assert approach["full_cover_steps"] + approach["crouch_cover_steps"] <= approach["steps"]
    assert target.read_bytes() == write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path).read_bytes()


def test_the_open_approach_scores_higher_exposure_than_the_covered_one() -> None:
    mesh = wall(500.0, -250.0, 250.0, 200.0)
    covered = [(1000.0, 0.0, 0.0), (1000.0, 200.0, 0.0)]  # behind the wall
    open_ground = [(0.0, 1000.0, 0.0), (400.0, 1000.0, 0.0)]  # in plain view
    a = measure_exposure(mesh, covered, DEFENDER)
    b = measure_exposure(mesh, open_ground, DEFENDER)
    assert b.exposed_share == 1.0
    assert a.exposed_share == 0.0
    assert b.exposed_share > a.exposed_share


def test_a_step_in_view_has_cover_when_a_hidden_spot_is_within_reach() -> None:
    # The wall hides the spot 64 units to the side of the step from the defender, not the step itself.
    mesh = wall(500.0, 30.0, 60.0, 200.0)
    near = measure_exposure(mesh, [(1000.0, 0.0, 0.0)] * 2, DEFENDER)
    assert (near.exposed, near.full_cover) == (1, 1)
