"""Touching nav areas at the same height get walk links where a standing hull can cross, and nowhere else."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import BrushPlanes, CollisionMesh, mesh_from_brushes
from mapgen.model.navgraph import STEP_HEIGHT
from mapgen.sim import hullroutes
from mapgen.sim.borderledges import rising_links, without_border_ledges
from mapgen.sim.inferlinks import (
    _candidates,
    _touching_height_gap,
    _walked_out,
    _without_way_out,
    with_exported_links,
    with_inferred_walk_links,
    with_ways_out,
)
from mapgen.sim.map import (
    SimArea,
    SimEdge,
    SimMap,
    build_sim_map,
    read_sim_map,
    sim_map_document,
    visibility_matrix,
    write_sim_map,
)
from mapgen.sim.movement import RUN_SPEED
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


def _edge(source: int, target: int) -> SimEdge:
    return SimEdge(source, target, 100.0, 0.5, "walk")


# Areas 2 and 3 lead to each other: the main part. Area 1 is alone.
MAIN = (_edge(2, 3), _edge(3, 2))


def _with_ways_out(sim: SimMap, mesh: CollisionMesh) -> SimMap:
    return with_ways_out(sim, mesh, hullroutes.blocked_links(sim, mesh))


def _out(*extra: tuple[float, ...], z: float = 0.0, gap: float = 50.0, edges: tuple[SimEdge, ...] = ()) -> SimMap:
    """The map of area 1 at height `z`, on a block of that height, and the main part `gap` units beside it."""
    x = 100.0 + gap
    block = [(-60.0, -300.0, 0.0, 60.0, 300.0, z)] if z > 0 else []
    sim = _map(_area(1, 0, z), _area(2, x), _area(3, x + 100), edges=(*MAIN, *edges))
    return _with_ways_out(sim, _mesh(*block, *extra))


@pytest.mark.parametrize(("gap", "linked"), [(0.0, True), (50.0, True), (64.0, True), (65.0, False)])
def test_an_area_without_a_way_out_gets_a_link_over_a_gap(gap: float, linked: bool) -> None:
    sim = _out(gap=gap)
    assert _links(sim) == ({(1, 2)} if linked else set())


@pytest.mark.parametrize(("height", "linked"), [(100.0, True), (190.0, True), (200.0, False)])
def test_a_drop_is_a_way_out_unless_the_fall_hurts(height: float, linked: bool) -> None:
    sim = _out(z=height)
    assert _links(sim) == ({(1, 2)} if linked else set())
    assert all(e.kind == "drop" and not e.stock_bots for e in sim.edges if e.inferred)


def test_a_fall_that_hurts_is_no_way_out_even_when_the_floor_rises_again_behind_it() -> None:
    # The far centre is only 100 lower, but between the two is a trench 250 deep.
    ground = (-400.0, -400.0, -20.0, 60.0, 400.0, 250.0)
    far = (130.0, -400.0, -20.0, 600.0, 400.0, 150.0)
    sim = _map(_area(1, 0, 250.0), _area(2, 160, 150.0), _area(3, 260, 150.0), edges=MAIN)
    assert _links(_with_ways_out(sim, _box_mesh([ground, far, (-400.0, -400.0, -40.0, 600.0, 400.0, 0.0)]))) == set()


def test_a_post_in_the_straight_way_leaves_the_area_without_a_link() -> None:
    assert _links(_out((70.0, -10.0, 0.0, 80.0, 10.0, 120.0))) == set()


def test_an_area_with_a_way_out_gets_no_more_links() -> None:
    assert _links(_out(edges=(_edge(1, 3),))) == set()


def test_a_link_no_hull_walks_is_no_way_out() -> None:
    # The nav leads from area 1 to area 4 behind a wall, and from there to the main part.
    wall = (-75.0, -300.0, 0.0, -65.0, 300.0, 120.0)
    sim = _map(_area(1, 0), _area(2, 150), _area(3, 250), _area(4, -150), edges=(*MAIN, _edge(1, 4), _edge(4, 2)))
    assert _links(_with_ways_out(sim, _mesh())) == set()
    assert (1, 2) in _links(_with_ways_out(sim, _mesh(wall)))


Profile = tuple[tuple[float, float], ...]


def _ridge(*tops: Profile) -> CollisionMesh:
    """A solid ground, the same for every y, under each line of `tops`: its points (x, z) from left to right."""
    brushes = []
    for (x0, z0), (x1, z1) in (pair for top in tops for pair in itertools.pairwise(top)):
        up = np.array([z0 - z1, 0.0, x1 - x0]) / np.hypot(x1 - x0, z1 - z0)
        normals = np.array([up, [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], np.float64)
        dists = np.array([up @ [x0, 0.0, z0], 40.0, x1, -x0, 300.0, 300.0])
        brushes.append(BrushPlanes(normals, dists, np.ones(6, np.bool_)))
    return mesh_from_brushes(brushes)


# From area 1, 100 up, a face of 63 degrees leads down to the main part.
STEEP: Profile = ((-100.0, 100.0), (60.0, 100.0), (110.0, 0.0), (500.0, 0.0))


def _slid(mesh: CollisionMesh, *edges: SimEdge, z: float = 100.0) -> SimMap:
    """The map of area 1 at height `z` and the main part on `mesh`, with its ways out. No hull walks from 1 to 2."""
    sim = _map(_area(1, 0, z), _area(2, 170), _area(3, 270), edges=(*MAIN, *edges))
    assert (1, 2) in hullroutes.blocked_links(sim, mesh)
    return _with_ways_out(sim, mesh)


def _out_of(sim: SimMap) -> list[tuple[int, int, bool]]:
    return [(e.source, e.target, e.inferred) for e in sim.edges if e.way_out]


def test_a_link_of_the_nav_down_a_steep_face_is_a_way_out() -> None:
    assert _out_of(_slid(_ridge(STEEP), _edge(1, 2))) == [(1, 2, False)]


def test_the_export_leaves_the_way_up_a_steep_face_shut(tmp_path: Path) -> None:
    mesh = _ridge(STEEP)
    sim = _map(_area(1, 0, 100.0), _area(2, 170), _area(3, 270), edges=(*MAIN, _edge(1, 2), _edge(2, 1)))
    after = with_exported_links(sim, mesh, tmp_path)
    assert _out_of(after) == [(1, 2, False)]
    assert json.loads(hullroutes.hull_links_path(tmp_path, "code_map").read_text())["blocked"] == [[2, 1]]


def test_a_steep_face_is_no_way_out_of_an_area_that_has_one() -> None:
    # Area 4 lies beside area 1, and a ladder leads down from it.
    ladder = SimEdge(4, 3, 100.0, 2.0, "ladder")
    sim = _map(
        *(_area(1, 0, 100.0), _area(2, 170), _area(3, 270), _area(4, -100, 100.0)),
        edges=(*MAIN, _edge(1, 2), _edge(1, 4), ladder),
    )
    mesh = _ridge(((-200.0, 100.0), *STEEP[1:]))
    assert (1, 2) in hullroutes.blocked_links(sim, mesh)
    assert _out_of(_with_ways_out(sim, mesh)) == []


def test_a_link_that_the_build_added_stays_shut_on_a_steep_face() -> None:
    assert _out_of(_slid(_ridge(STEEP), replace(_edge(1, 2), inferred=True))) == []


def test_a_wall_at_the_foot_of_a_steep_face_leaves_it_shut() -> None:
    wall: Profile = ((112.0, 200.0), (118.0, 200.0))
    assert _out_of(_slid(_ridge(STEEP, wall), _edge(1, 2))) == []


def test_nobody_climbs_out_of_a_trench_with_steep_sides() -> None:
    trench: Profile = ((-100.0, 100.0), (20.0, 100.0), (70.0, -20.0), (110.0, 60.0), (500.0, 60.0))
    sim = _map(_area(1, 0, 100.0), _area(2, 170, 60.0), _area(3, 270, 60.0), edges=(*MAIN, _edge(1, 2)))
    mesh = _ridge(trench)
    assert (1, 2) in hullroutes.blocked_links(sim, mesh)
    assert _out_of(_with_ways_out(sim, mesh)) == []


@pytest.mark.parametrize(("height", "out"), [(180.0, [(1, 2, False)]), (240.0, [])])
def test_a_slide_ends_in_no_fall_that_hurts(height: float, out: list[tuple[int, int, bool]]) -> None:
    # A steep face of 60 units, and behind it a drop of `height`.
    top = height + 60.0
    edge: Profile = ((-100.0, top), (60.0, top), (90.0, height))
    assert _out_of(_slid(_ridge(edge, ((90.0, 0.0), (500.0, 0.0))), _edge(1, 2), z=top)) == out


def test_the_tests_of_the_other_links_leave_a_way_out_open() -> None:
    # They ask for more, a walk from each corner of the area too, so they could shut a way out again.
    sim = _out()
    wall = _mesh((70.0, -300.0, 0.0, 80.0, 300.0, 120.0))
    plain = replace(sim, edges=tuple(replace(e, way_out=False) for e in sim.edges))
    assert (1, 2) in hullroutes.route_blocks(plain, wall)
    assert (1, 2) not in hullroutes.route_blocks(sim, wall)
    stairs = replace(sim, areas=(sim.areas[0], _area(2, 100, 15.0), sim.areas[2]))
    assert (1, 2) not in rising_links(stairs)
    assert (1, 2) in rising_links(replace(stairs, edges=plain.edges))


def test_the_export_opens_the_way_into_a_part_that_got_a_way_out(tmp_path: Path) -> None:
    mesh = _mesh()
    before = _map(_area(1, 0), _area(2, 150), _area(3, 250), edges=(*MAIN, _edge(2, 1)))
    assert hullroutes.route_blocks(before, mesh) == {(2, 1)}
    after = with_exported_links(before, mesh, tmp_path)
    assert _links(after) == {(1, 2)}
    assert json.loads(hullroutes.hull_links_path(tmp_path, "code_map").read_text())["blocked"] == []


def test_the_files_of_the_export_are_those_the_loader_would_make(tmp_path: Path) -> None:
    # Area 2 lies on a ledge that is no step up, so its link from the main part is shut; area 1 has no way out.
    ledge = (150.0, -300.0, 0.0, 260.0, 300.0, 30.0)
    mesh = _mesh(ledge)
    links = [(2, 3), (3, 2), (3, 4), (4, 3), (2, 4), (4, 2)]
    areas = (_area(1, 0), _area(2, 100), _area(3, 200, 30.0), _area(4, 300))
    sim = _map(*areas, edges=tuple(_edge(a, b) for a, b in links))
    after = with_exported_links(sim, mesh, tmp_path / "export")
    made = without_border_ledges(hullroutes.with_hull_links(after, mesh, tmp_path / "load"), mesh, tmp_path / "load")
    files = sorted(p.name for p in (tmp_path / "export").iterdir())
    assert files == ["code_map.borderledges.json", "code_map.simhull.json"]
    assert (2, 3) in made.blocked_links
    for name in files:
        assert (tmp_path / "export" / name).read_bytes() == (tmp_path / "load" / name).read_bytes()


def test_a_way_out_survives_the_map_file(tmp_path: Path) -> None:
    sim = _out()
    read = read_sim_map(write_sim_map(sim, tmp_path))
    assert [(e.source, e.target, e.inferred, e.way_out) for e in read.edges] == [
        (2, 3, False, False),
        (3, 2, False, False),
        (1, 2, True, True),
    ]


def test_vectorized_candidates_match_pairwise_touching_height_gap_exactly() -> None:
    sloped = SimArea(
        5,
        (200.0, 0.0, 8.0),
        0,
        ((150.0, -50.0, 0.0), (250.0, -50.0, 16.0), (250.0, 50.0, 16.0), (150.0, 50.0, 0.0)),
        None,
    )
    high = _area(6, 100.0, 25.0)
    far_gap = _area(7, 300.0, 16.0)
    areas = (_area(1, 0.0), _area(2, 100.0, 10.0), _area(3, 100.0, 18.0), _area(4, 132.0, 0.0), sloped, high, far_gap)
    existing = (SimEdge(1, 2, 100.0, 0.5, "walk"),)
    sim = _map(*areas, edges=existing)

    got = _candidates(sim)

    linked = {(e.source, e.target) for e in sim.edges}
    ordered = sorted(sim.areas, key=lambda a: a.id)
    expected: list[SimEdge] = []
    for i, first in enumerate(ordered):
        for second in ordered[i + 1 :]:
            if (first.id, second.id) in linked and (second.id, first.id) in linked:
                continue
            found = _touching_height_gap(first, second)
            if found is None or found[1] > STEP_HEIGHT:
                continue
            distance = float(np.linalg.norm(np.asarray(first.center) - np.asarray(second.center)))
            for source, target in ((first.id, second.id), (second.id, first.id)):
                if (source, target) not in linked:
                    expected.append(SimEdge(source, target, distance, distance / RUN_SPEED, "walk", False, True))

    assert got == expected


def test_deferred_shift_groups_across_multiple_tile_runs_preserve_exact_inferred_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Spread touching areas across two 1024-unit tiles with a narrow wall gap and a solid wall,
    # then force `_stack_bytes()` tiny so `blocked_links` flushes tiles across multiple runs and
    # defers shifted-grid evaluation across runs.
    areas = (
        _area(1, 0.0),
        _area(2, 100.0),
        _area(3, 1200.0),
        _area(4, 1300.0),
    )
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 1600.0, 200.0, 0.0), (1245.0, -200.0, 0.0, 1255.0, 200.0, 120.0)])
    sim = _map(*areas)

    baseline = with_inferred_walk_links(sim, mesh)
    monkeypatch.setattr(hullroutes, "_stack_bytes", lambda: 1)
    deferred = with_inferred_walk_links(sim, mesh)

    assert deferred.edges == baseline.edges
    assert _links(deferred) == {(1, 2), (2, 1)}


def test_cached_portal_helper_matches_portals_exactly() -> None:
    a = _area(1, 0.0)
    b = _area(2, 100.0, 12.0)
    c = SimArea(
        3,
        (200.0, 0.0, 8.0),
        0,
        ((150.0, -50.0, 0.0), (250.0, -50.0, 16.0), (250.0, 50.0, 16.0), (150.0, 50.0, 0.0)),
        None,
    )
    far = _area(4, 500.0)
    cache: dict[int, tuple[np.ndarray, np.ndarray, tuple[float, float, float, float, float], float]] = {}
    for src, dst in ((a, b), (b, a), (b, c), (c, b), (a, far)):
        ref = hullroutes._portals(src, dst)
        got = hullroutes._portals_from_cached(src, dst, cache)
        if not ref:
            assert got is None
        else:
            assert got is not None
            for f_idx, (r0, r1) in enumerate(ref):
                assert np.array_equal(got[f_idx, 0], r0)
                assert np.array_equal(got[f_idx, 1], r1)


def test_walked_out_uses_tight_sub_boxes_and_matches_whole_map_field(monkeypatch: pytest.MonkeyPatch) -> None:
    # Wide map so a single pair's grid-aligned sub-box is far smaller than the whole map.
    a1 = _area(1, 0.0)
    a2 = _area(2, 150.0)
    a3 = _area(3, 1500.0)
    a4 = _area(4, 1600.0)
    sim = _map(a1, a2, a3, a4, edges=(_edge(2, 3), _edge(3, 2), _edge(3, 4), _edge(4, 3)))
    mesh = _box_mesh([(-200.0, -400.0, -20.0, 1800.0, 400.0, 0.0)])
    pairs = [(a1, a2)]

    # Reference: populate the whole-map field cache so `_walked_out` uses the cached whole-map grid.
    from mapgen.sim import hullfield  # noqa: PLC0415

    triangles = hullfield.mesh_triangles(mesh)
    hullroutes._whole_map_field(triangles, sim)
    ref = _walked_out(sim, mesh, pairs)

    # Now clear the cache and assert `_whole_map_field` is NOT called when tight sub-boxes suffice.
    triangles._field_cache.clear()
    monkeypatch.setattr(
        hullroutes,
        "_whole_map_field",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("_whole_map_field should not run")),
    )
    got = _walked_out(sim, mesh, pairs)
    assert got == ref == [(a1, a2)]


def test_without_way_out_dead_end_links_and_cut_off_stages_match_networkx() -> None:
    import networkx as nx  # noqa: PLC0415

    from mapgen.sim.map import SimObjective, SimStage, SimZone  # noqa: PLC0415

    # Main SCC: 2 <-> 3. Ancestor of main: 1 -> 3 (enters main via non-min node 3!).
    # Dead end without objective: 2 -> 4 -> 5. Dead end with objective: 3 -> 6 -> 7 (obj at 7).
    # Isolated node: 8.
    areas = tuple(_area(i, float(i * 100)) for i in range(1, 9))
    edges = (
        _edge(1, 3),
        _edge(2, 3),
        _edge(3, 2),
        _edge(2, 4),
        _edge(4, 5),
        _edge(3, 6),
        _edge(6, 7),
    )
    stages = (
        SimStage(
            0,
            SimObjective("cache", (700.0, 0.0, 0.0), (7,)),
            SimZone("sz0", 2, (), (1,)),
            None,
        ),
        SimStage(
            1,
            SimObjective("cache", (800.0, 0.0, 0.0), (8,)),
            SimZone("sz1", 2, (), (1, 2)),
            None,
        ),
    )
    sim = SimMap("graph_test", 2, areas, edges, visibility_matrix([a.id for a in areas], {}), stages)

    # Verify `_without_way_out` finds {4, 5, 6, 7, 8} (NOT 1, which leads into node 3 of main SCC).
    assert _without_way_out(sim, frozenset()) == frozenset({4, 5, 6, 7, 8})
    # Verify `dead_end_links` shuts (2, 4) but keeps (3, 6) open because 7 is an objective.
    assert hullroutes.dead_end_links(sim, frozenset()) == frozenset({(2, 4)})
    # Verify `cut_off_stages` matches networkx reference.
    graph = sim.graph("human")
    expected_cut: list[int] = []
    for k, stage in enumerate(sim.stages):
        assert stage.attacker_spawn is not None
        spawns = [a for a in stage.attacker_spawn.nav_areas if a in graph]
        reached = set(spawns).union(*(nx.descendants(graph, a) for a in spawns))
        if not reached & set(stage.objective_areas):
            expected_cut.append(k)
    assert hullroutes.cut_off_stages(sim) == expected_cut == [1]
