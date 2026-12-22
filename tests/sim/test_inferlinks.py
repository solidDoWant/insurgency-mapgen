"""Touching nav areas at the same height get walk links where a standing hull can cross, and nowhere else."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullroutes
from mapgen.sim.inferlinks import with_inferred_walk_links
from mapgen.sim.map import SimArea, SimEdge, SimMap, build_sim_map, sim_map_document, visibility_matrix
from tests.sim.test_hull_clip import _box_mesh

FIXTURES = Path(__file__).parents[1] / "fixtures"
GROUND = (-400.0, -400.0, -20.0, 600.0, 400.0, 0.0)
WALL = (45.0, -300.0, 0.0, 55.0, 300.0, 120.0)


def _area(area_id: int, x: float, z: float = 0.0) -> SimArea:
    corners = ((x - 50, -50, z), (x + 50, -50, z), (x + 50, 50, z), (x - 50, 50, z))
    return SimArea(area_id, (x, 0.0, z), 0, corners, None)


def _map(*areas: SimArea, edges: tuple[SimEdge, ...] = ()) -> SimMap:
    ids = [a.id for a in areas]
    return SimMap("code_map", None, tuple(areas), edges, visibility_matrix(ids, {}), ())


def _mesh(*extra: tuple[float, ...]) -> CollisionMesh:
    return _box_mesh([GROUND, *extra])


def _links(sim: SimMap) -> set[tuple[int, int]]:
    return {(e.source, e.target) for e in sim.edges if e.inferred}


def test_touching_areas_get_a_walk_link_each_way() -> None:
    sim = with_inferred_walk_links(_map(_area(1, 0), _area(2, 100)), _mesh())
    assert _links(sim) == {(1, 2), (2, 1)}
    assert sim.inferred_link_count == 2
    assert all(e.kind == "walk" and not e.stock_bots for e in sim.edges)
    assert sim.graph("human").has_edge(1, 2)
    assert not sim.graph("stock_bot").has_edge(1, 2)


def test_a_wall_between_touching_areas_leaves_them_unlinked() -> None:
    sim = with_inferred_walk_links(_map(_area(1, 0), _area(2, 100)), _mesh(WALL))
    assert _links(sim) == set()


def test_the_search_for_links_does_not_make_the_slow_exact_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    # A big map has thousands of touching areas with a wall between them.
    def slow(*_: object) -> frozenset[tuple[int, int]]:
        raise AssertionError("the exact walk ran")

    monkeypatch.setattr(hullroutes, "_walked_exactly", slow)
    sim = with_inferred_walk_links(_map(_area(1, 0), _area(2, 100)), _mesh(WALL))
    assert _links(sim) == set()


@pytest.mark.parametrize(("rise", "linked"), [(18.0, True), (18.5, False)])
def test_the_height_step_limit_is_eighteen_units(rise: float, linked: bool) -> None:
    sim = _map(_area(1, 0), _area(2, 100, rise))
    # A floor under both areas, so only the step limit decides.
    mesh = _box_mesh([GROUND, (50.0, -300.0, -20.0, 600.0, 300.0, rise)])
    assert bool(_links(with_inferred_walk_links(sim, mesh))) is linked


@pytest.mark.parametrize(("gap", "linked"), [(32.0, True), (33.0, False)])
def test_edges_up_to_thirty_two_units_apart_touch(gap: float, linked: bool) -> None:
    sim = _map(_area(1, 0), _area(2, 100 + gap))
    assert bool(_links(with_inferred_walk_links(sim, _mesh()))) is linked


def test_a_link_the_nav_has_is_not_replaced_and_the_other_way_is_added() -> None:
    nav = SimEdge(1, 2, 100.0, 9.0, "walk")
    sim = with_inferred_walk_links(_map(_area(1, 0), _area(2, 100), edges=(nav,)), _mesh())
    assert sim.edges[0] == nav
    assert _links(sim) == {(2, 1)}


def test_areas_far_apart_get_no_link() -> None:
    assert _links(with_inferred_walk_links(_map(_area(1, 0), _area(2, 500)), _mesh())) == set()


def test_inferred_links_survive_the_map_document_and_the_output_is_stable() -> None:
    sim = with_inferred_walk_links(_map(_area(1, 0), _area(2, 100)), _mesh())
    again = with_inferred_walk_links(_map(_area(1, 0), _area(2, 100)), _mesh())
    document = sim_map_document(sim)
    assert document == sim_map_document(again)
    assert [e.get("inferred") for e in document["edges"]] == [True, True]  # ty: ignore[not-iterable]


def test_a_map_without_inferred_links_writes_no_inferred_field() -> None:
    sim = _map(_area(1, 0), _area(2, 100), edges=(SimEdge(1, 2, 100.0, 1.0, "walk"),))
    assert "inferred" not in sim_map_document(sim)["edges"][0]  # ty: ignore[not-subscriptable]


def test_a_built_map_has_the_links_between_touching_areas() -> None:
    sim = build_sim_map(FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.bsp")
    # Areas 1 and 2, and 1 and 3, touch on an open floor and have no nav connection.
    assert _links(sim) == {(1, 2), (2, 1), (1, 3), (3, 1)}


@pytest.mark.parametrize("kind", ["prop_faces", "clip_faces"])
def test_a_prop_or_player_clip_between_touching_areas_leaves_them_unlinked(kind: str) -> None:
    solid = _mesh(WALL)
    marks = {kind: (solid.vertices[solid.faces][:, :, 2] > 0).any(axis=1)}
    mesh = CollisionMesh(solid.vertices, solid.faces, **marks)
    assert _links(with_inferred_walk_links(_map(_area(1, 0), _area(2, 100)), mesh)) == set()
