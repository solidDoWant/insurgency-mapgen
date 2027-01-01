"""The links a player's hull cannot pass are left out of every route of a whole map, kept beside the map
files, and carried into a region cut from it."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavLadder
from mapgen.model.objectives import ObjectiveGraph
from mapgen.sim import boxwalk, hullfield, hullroutes, regions
from mapgen.sim.hullroutes import (
    _through_shut_doors,
    blocked_links,
    cut_off_stages,
    dead_end_links,
    hull_links_path,
    with_hull_links,
)
from mapgen.sim.map import (
    BUILD_REVISION,
    SimArea,
    SimDoor,
    SimEdge,
    SimMap,
    SimMapError,
    SimObjective,
    SimStage,
    SimZone,
    sim_map_from_parts,
    source_stamp,
    visibility_matrix,
    write_sim_map,
)
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import Region, load_exported_sources, write_mesh
from tests.model.test_navgraph import area as nav_area
from tests.model.test_navgraph import mesh as nav_mesh
from tests.sim.support import stamp_export
from tests.sim.test_hull_clip import _box_mesh, _yard
from tests.sim.test_hullfield import _field

# Area ids of the yard are x * 5 + y. The first crate stands on the link between areas 0 and 5 (and over
# area 5's centre); areas 20 and 21 are far from every crate.
THROUGH_CRATE = ((0, 5), (5, 0))
CLEAR = ((20, 21), (21, 20))


def _walk(sim: SimMap, start: int, target: int) -> list[tuple[int, int]]:
    first, _ = sim.next_hops([target])
    index = {a.id: i for i, a in enumerate(sim.areas)}
    here, links = start, []
    while here != target:
        edge = sim.edges[int(first[0, index[here]])]
        links.append((edge.source, edge.target))
        here = edge.target
    return links


def test_no_link_leads_into_a_dead_end_unless_an_objective_is_there() -> None:
    """Areas 23 and 24 of the yard (ids x * 5 + y) lead to each other and to no other area; area 0 can only be left."""
    sim = replace(_yard("yard_coop").sim, stages=())
    links = {(e.source, e.target) for e in sim.edges}
    dead, start = {23, 24}, 0
    into = {(a, b) for a, b in links if a not in dead and b in dead}
    assert into
    assert (23, 24) in links
    blocked = frozenset((a, b) for a, b in links if (a in dead and b not in dead) or b == start)
    assert dead_end_links(sim, blocked) == into
    assert dead_end_links(sim, frozenset()) == frozenset()
    goal = SimObjective("cache", sim.areas[24].center, (24,))
    assert dead_end_links(replace(sim, stages=(SimStage(0, goal, None, None),)), blocked) == frozenset()
    # A spawn zone is nowhere to go, and a goal in the main part opens no dead end beside it.
    goal = SimObjective("cache", sim.areas[12].center, (12,))
    spawn = SimZone("defend", 3, (sim.areas[24].center,), (24,))
    assert dead_end_links(replace(sim, stages=(SimStage(0, goal, None, spawn),)), blocked) == into


def test_a_link_through_a_crate_is_in_no_route_and_a_clear_link_is() -> None:
    source = _yard("yard_coop")
    assert source.mesh is not None
    sim = with_hull_links(source.sim, source.mesh)
    for link in THROUGH_CRATE:
        assert link in sim.blocked_links
        assert not sim.graph("human").has_edge(*link)
        assert not sim.graph("stock_bot").has_edge(*link)
    for link in CLEAR:
        assert link not in sim.blocked_links
        assert sim.graph("human").has_edge(*link)
    walk = _walk(sim, 0, 20)
    assert walk[-1][1] == 20
    assert not set(walk) & sim.blocked_links


def test_a_map_without_checked_links_routes_over_every_link() -> None:
    sim = _yard("yard_coop").sim
    assert sim.graph("human").has_edge(0, 5)
    assert _walk(sim, 0, 20)[0] in {(0, 5), (0, 1)}


def test_the_left_out_links_are_kept_beside_the_map_and_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _yard("yard_coop")
    assert source.mesh is not None
    built = with_hull_links(source.sim, source.mesh, tmp_path)
    kept = hull_links_path(tmp_path, "yard_coop").read_bytes()
    again = tmp_path / "again"
    with_hull_links(source.sim, source.mesh, again)
    assert hull_links_path(again, "yard_coop").read_bytes() == kept

    def refuse(*_: object, **__: object) -> frozenset[tuple[int, int]]:
        raise AssertionError("the kept links were built again")

    with monkeypatch.context() as patch:
        patch.setattr(hullroutes, "blocked_links", refuse)
        assert with_hull_links(source.sim, source.mesh, tmp_path).blocked_links == built.blocked_links

    # Another mesh (no crates) does not match the stamp: the links are built again, and none is left out.
    ground = _box_mesh([(-200.0, -200.0, -20.0, 580.0, 580.0, 0.0)])
    assert with_hull_links(source.sim, ground, tmp_path).blocked_links == frozenset()


def test_a_region_cut_from_the_map_keeps_the_left_out_links_inside_it() -> None:
    source = _yard("yard_coop")
    assert source.mesh is not None
    sim = with_hull_links(source.sim, source.mesh)
    ids = (0, 1, 5, 6)
    region = Region("yard_coop", 0, ids, np.zeros((4, 3), np.float32), ((),) * 4, np.eye(4, dtype=np.bool_))
    cut = region_sim_map(sim, region)
    assert set(THROUGH_CRATE) <= cut.blocked_links
    assert all(a in ids and b in ids for a, b in cut.blocked_links)
    assert not cut.graph("human").has_edge(0, 5)


def test_exported_region_sources_route_only_over_links_the_hull_passes(tmp_path: Path) -> None:
    source = _yard("yard_coop")
    assert source.mesh is not None
    write_sim_map(source.sim, tmp_path)
    write_mesh(tmp_path / "yard_coop.simmesh.npz", source.mesh)
    stamp_export(tmp_path, "yard_coop")
    sim = load_exported_sources(tmp_path, ["yard_coop"])["yard_coop"].sim
    assert set(THROUGH_CRATE) <= sim.blocked_links
    assert not sim.graph("human").has_edge(0, 5)
    assert hull_links_path(tmp_path, "yard_coop").is_file()


def _yard_with_area_5_filled() -> tuple[SimMap, CollisionMesh]:
    """The yard with a block over the whole of area 5 and a little more: no hull stands within reach of its centre."""
    source = _yard("yard_coop")
    corners = np.array(next(a.corners for a in source.sim.areas if a.id == 5), np.float64)
    low, high = corners.min(axis=0) - 8.0, corners.max(axis=0) + 8.0
    block = (float(low[0]), float(low[1]), 0.0, float(high[0]), float(high[1]), 100.0)
    return source.sim, _box_mesh([(-200.0, -200.0, -20.0, 580.0, 580.0, 0.0), block])


def test_a_stage_whose_objective_only_crates_lead_to_is_reported_cut_off() -> None:
    yard, mesh = _yard_with_area_5_filled()
    spawn = SimZone("spawn", 2, (), (0,))

    def stage(index: int, objective: int) -> SimStage:
        return SimStage(index, SimObjective("cache", (0.0, 0.0, 0.0), (objective,)), spawn, None)

    # A block fills area 5, so the hull passes no link into it; area 20 is in the open.
    sim = replace(yard, stages=(stage(0, 20), stage(1, 5)))
    assert cut_off_stages(sim) == []
    assert cut_off_stages(with_hull_links(sim, mesh)) == [1]


def test_an_objective_down_a_drop_the_hull_cannot_climb_back_stays_reachable() -> None:
    # A platform 100 units high (areas 0 and 1) and the ground in front of it (area 2): the hull drops from
    # 1 to 2 but cannot climb back.
    spots = ((0.0, 0.0, 100.0), (96.0, 0.0, 100.0), (240.0, 0.0, 0.0))
    areas = tuple(
        SimArea(
            i, (x, y, z), 0, ((x - 40, y - 40, z), (x + 40, y - 40, z), (x + 40, y + 40, z), (x - 40, y + 40, z)), None
        )
        for i, (x, y, z) in enumerate(spots)
    )
    links = ((0, 1), (1, 0), (1, 2), (2, 1))
    edges = tuple(SimEdge(a, b, 96.0, 1.0, "walk" if a != 1 or b != 2 else "drop") for a, b in links)
    objective = SimObjective("cache", spots[2], (2,))
    stage = SimStage(0, objective, SimZone("spawn", 2, (), (0,)), None)
    every = {i: [0, 1, 2] for i in range(3)}
    sim = SimMap("ledge_coop", 2, areas, edges, visibility_matrix([0, 1, 2], every), (stage,))
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (-60.0, -60.0, 0.0, 140.0, 60.0, 100.0)])
    checked = with_hull_links(sim, mesh)
    assert (2, 1) in checked.blocked_links
    assert (1, 2) not in checked.blocked_links
    assert cut_off_stages(checked) == []


def _area(i: int, x: float, y: float, z: float) -> SimArea:
    corners = ((x - 40, y - 40, z), (x + 40, y - 40, z), (x + 40, y + 40, z), (x - 40, y + 40, z))
    return SimArea(i, (x, y, z), 0, corners, None)


def test_a_link_under_a_brush_open_at_the_bottom_high_above_stays_passable() -> None:
    # The exporter leaves out the sky sides of brushes, so a brush high over the ground can lack its
    # underside. Areas 0 and 1 stand on the ground under such a brush (700 to 800 units up); areas 2 and 3
    # stand on a tower 650 units high far away, so the map's heights reach the brush.
    ground = (-200.0, -200.0, -20.0, 3300.0, 200.0, 0.0)
    tower = (2900.0, -100.0, 0.0, 3200.0, 100.0, 650.0)
    open_box = _box_mesh([(-100.0, -100.0, 700.0, 200.0, 100.0, 800.0)])
    underside = [8, 9]  # the two triangles of the box's bottom side
    open_faces = np.delete(open_box.faces, underside, axis=0)
    solid = _box_mesh([ground, tower])
    mesh = CollisionMesh(
        np.concatenate([solid.vertices, open_box.vertices]),
        np.concatenate([solid.faces, open_faces + len(solid.vertices)]),
    )
    areas = (
        _area(0, 0.0, 0.0, 0.0),
        _area(1, 96.0, 0.0, 0.0),
        _area(2, 3000.0, 0.0, 650.0),
        _area(3, 3096.0, 0.0, 650.0),
    )
    links = ((0, 1), (1, 0), (2, 3), (3, 2))
    edges = tuple(SimEdge(a, b, 96.0, 1.0, "walk") for a, b in links)
    every = {i: [0, 1, 2, 3] for i in range(4)}
    sim = SimMap("sky_coop", 2, areas, edges, visibility_matrix([0, 1, 2, 3], every), ())
    assert with_hull_links(sim, mesh).blocked_links == frozenset()


def test_a_link_whose_walk_slides_around_a_pillar_is_passable() -> None:
    # The pillar stands across the diagonal: the hull slides along it, in moves shorter than a stride.
    field = _field((55.0, 30.0, 0.0, 85.0, 50.0, 120.0))
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    centers = np.array([[0.0, 0.0, 0.0], [140.0, 140.0, 0.0]], np.float32)
    assert hullroutes.passable_links(grid, centers, [(0, 1), (1, 0)]).tolist() == [True, True]


def test_only_stages_the_hull_cuts_off_are_warned_about(caplog: pytest.LogCaptureFixture) -> None:
    yard, mesh = _yard_with_area_5_filled()
    spawn = SimZone("spawn", 2, (), (0,))

    def stage(index: int, objective: int) -> SimStage:
        return SimStage(index, SimObjective("cache", (0.0, 0.0, 0.0), (objective,)), spawn, None)

    # A block fills area 5; no nav link at all leads to area 999.
    sim = replace(yard, stages=(stage(0, 5), stage(1, 999)))
    with caplog.at_level("WARNING", logger="mapgen.sim.hullroutes"):
        with_hull_links(sim, mesh)
    warned = [r.getMessage() for r in caplog.records if "no walk" in r.getMessage()]
    assert warned == ["yard_coop stage 0: no walk the hull passes leads from the attacker spawn to the objective"]


def test_a_link_whose_centre_line_meets_a_pillar_is_passed_round_it() -> None:
    source = _yard("yard_coop")
    # A pillar on the straight line between the centres of areas 20 and 21, narrower than the gap the hull
    # needs on one side: the two areas border each other, so a player walks round it.
    pillar = (378.0, 40.0, 0.0, 390.0, 56.0, 100.0)
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 580.0, 580.0, 0.0), pillar])
    sim = with_hull_links(source.sim, mesh)
    assert (20, 21) not in sim.blocked_links
    assert (21, 20) not in sim.blocked_links


def test_a_link_whose_border_is_walled_off_stays_left_out() -> None:
    source = _yard("yard_coop")
    # A wall along the whole border between areas 20 and 21: no way round it.
    wall = (300.0, 40.0, 0.0, 470.0, 56.0, 100.0)
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 580.0, 580.0, 0.0), wall])
    sim = with_hull_links(source.sim, mesh)
    assert (20, 21) in sim.blocked_links
    assert (21, 20) in sim.blocked_links


def test_an_open_roof_far_above_the_links_does_not_hide_the_floor_under_it() -> None:
    source = _yard("yard_coop")
    ground = _box_mesh([(-200.0, -200.0, -20.0, 580.0, 580.0, 0.0)])
    # One upward-facing sheet 200 units over the floor, with no underside: read as a solid, it would bury the floor.
    corners = np.array([(-200.0, -200.0, 200.0), (580.0, -200.0, 200.0), (580.0, 580.0, 200.0), (-200.0, 580.0, 200.0)])
    roof = CollisionMesh(
        np.concatenate([ground.vertices, corners]),
        np.concatenate([ground.faces, np.array([[8, 9, 10], [8, 10, 11]], np.int64)]),
    )
    sim = with_hull_links(source.sim, roof)
    assert sim.blocked_links == frozenset()


def test_a_link_from_an_area_whose_centre_has_no_room_is_walked_from_its_border() -> None:
    source = _yard("yard_coop")
    # A post beside the centre of area 20 leaves no room for the hull there, but the border to area 21 is clear.
    post = (395.0, -10.0, 0.0, 420.0, 10.0, 100.0)
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 580.0, 580.0, 0.0), post])
    sim = with_hull_links(source.sim, mesh)
    assert (20, 21) not in sim.blocked_links


def _pair_of_areas(*boxes: tuple[float, float, float, float, float, float]) -> tuple[SimMap, CollisionMesh]:
    """Two areas on a floor, 100 units of floor between them, linked both ways, and `boxes`."""
    areas = (_area(0, 0.0, 0.0, 0.0), _area(1, 180.0, 0.0, 0.0))
    edges = tuple(SimEdge(a, b, 180.0, 1.0, "walk") for a, b in ((0, 1), (1, 0)))
    sim = SimMap("pair_coop", 2, areas, edges, visibility_matrix([0, 1], {0: [0, 1], 1: [0, 1]}), ())
    return sim, _box_mesh([(-300.0, -300.0, -20.0, 480.0, 300.0, 0.0), *boxes])


def test_a_link_from_a_centre_without_room_to_an_area_it_does_not_touch_is_used_when_a_player_walks_it() -> None:
    # The crate leaves no room at the centre of area 0, and the areas share no border to walk from.
    sim, mesh = _pair_of_areas((-60.0, -40.0, 0.0, -8.0, 40.0, 60.0))
    # Both ways: the area is the near end of one link and the far end of the other.
    assert with_hull_links(sim, mesh).blocked_links == frozenset()


def test_a_link_the_mover_does_not_walk_on_the_field_of_the_whole_map_stays_blocked() -> None:
    # Five floors far above the areas, and an area on top: the field of the map keeps only the top floors of a column.
    # The small fields of the exact walk don't reach that high, so they still hold the ground.
    crate = (-60.0, -40.0, 0.0, -8.0, 40.0, 60.0)
    heights = (300.0, 420.0, 540.0, 660.0, 780.0)
    floors = [(-300.0, -300.0, z - 10.0, 480.0, 300.0, z) for z in heights]
    sim, mesh = _pair_of_areas(crate, *floors)
    assert with_hull_links(sim, mesh).blocked_links == frozenset()
    tall = replace(
        sim, areas=(*sim.areas, _area(2, 0.0, 0.0, heights[-1])), visibility=visibility_matrix([0, 1, 2], {})
    )
    # The way back ends 64 units short of the centre, which the first walk over the tiles already finds open.
    assert with_hull_links(tall, mesh).blocked_links == {(0, 1)}


def test_a_link_only_a_detour_leads_over_stays_blocked_because_the_mover_goes_straight() -> None:
    wall = (80.0, -70.0, 0.0, 90.0, 70.0, 128.0)
    sim, mesh = _pair_of_areas(wall)
    corners = [np.array(a.corners, np.float64) for a in sim.areas]
    assert boxwalk.box_walks(mesh.vertices[mesh.faces], *corners)
    assert with_hull_links(sim, mesh).blocked_links == {(0, 1), (1, 0)}


def test_a_link_the_mover_gets_over_only_in_the_field_stays_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    sim, mesh = _pair_of_areas((-60.0, -40.0, 0.0, -8.0, 40.0, 60.0))
    monkeypatch.setattr(boxwalk, "box_walks", lambda *_, **__: False)
    assert (0, 1) in with_hull_links(sim, mesh).blocked_links


def test_a_link_on_the_ground_is_passed_although_a_far_link_in_the_tile_ends_under_many_floors() -> None:
    source = _yard("yard_coop")
    ground = _box_mesh([(-200.0, -200.0, -20.0, 580.0, 580.0, 0.0)])
    corners = [(-200.0, -200.0), (580.0, -200.0), (580.0, 580.0), (-200.0, 580.0)]
    heights = (120.0, 160.0, 200.0, 240.0, 280.0)
    vertices = [ground.vertices]
    faces = [ground.faces]
    for n, z in enumerate(heights):
        base = len(ground.vertices) + 4 * n
        vertices.append(np.array([(x, y, z) for x, y in corners]))
        faces.append(np.array([[base, base + 1, base + 2], [base, base + 2, base + 3]], np.int64))
    mesh = CollisionMesh(np.concatenate(vertices), np.concatenate(faces))
    # Area 23 stands far above the ground, so the link from area 24 to it ends under every slab.
    areas = tuple(replace(a, center=(a.center[0], a.center[1], 300.0)) if a.id == 23 else a for a in source.sim.areas)
    sim = with_hull_links(replace(source.sim, areas=areas), mesh)
    assert (20, 21) not in sim.blocked_links


def _corridor(gap: float, offset: float) -> CollisionMesh:
    """The yard's ground with two walls along area 20's link to area 21, `gap` apart, centred `offset` off the line."""
    low, high = 384.0 + offset - gap / 2, 384.0 + offset + gap / 2
    return _box_mesh(
        [
            (-200.0, -200.0, -20.0, 580.0, 580.0, 0.0),
            (low - 100.0, -100.0, 0.0, low, 200.0, 100.0),
            (high, -100.0, 0.0, high + 100.0, 200.0, 100.0),
        ]
    )


def test_a_passage_as_wide_as_the_hull_is_passed_wherever_the_grid_falls_on_its_walls() -> None:
    source = _yard("yard_coop")
    for offset in (0.0, 1.0, 2.0, 3.0):
        sim = with_hull_links(source.sim, _corridor(34.0, offset))
        assert (20, 21) not in sim.blocked_links, offset


def test_a_passage_narrower_than_the_hull_stays_left_out() -> None:
    sim = with_hull_links(_yard("yard_coop").sim, _corridor(20.0, 0.0))
    assert (20, 21) in sim.blocked_links


def _flat_grid(nx: int, ny: int, wall_column: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    floors = np.full((nx, ny, 4), -np.inf, np.float32)
    free = np.zeros((nx, ny, 4), np.float32)
    floors[:, :, 0] = 0.0
    free[:, :, 0] = 500.0
    # A column of cells without floor is solid: no hull fits there.
    floors[wall_column, :, 0] = -np.inf
    free[wall_column, :, 0] = 0.0
    return floors, free, np.zeros(2, np.float32)


def test_walks_compile_for_few_shapes_however_many_fields_and_batches_there_are() -> None:
    hullroutes._walk_links.clear_cache()  # ty: ignore[missing-attribute]
    rng = np.random.default_rng(3)
    calls = 0
    counts = (1, 2, 3, 5, 9, 17)
    for nx, ny in [(40, 60), (55, 61), (90, 130), (101, 77), (150, 200), (33, 250)]:
        grid = _flat_grid(nx, ny, wall_column=nx // 2)
        starts = np.zeros((sum(counts), 3), np.float32)
        starts[:, :2] = rng.uniform(40, 8 * min(nx, ny) - 40, (sum(counts), 2))
        ends = starts + np.array([16.0, 0.0, 0.0], np.float32)
        # A walk does not depend on the others of its call, so one unpadded call is the reference of every batch.
        expected = np.asarray(
            hullroutes._walk_links(*(jnp.asarray(g) for g in grid), jnp.asarray(starts), jnp.asarray(ends), strides=16)
        )
        assert expected.any()
        first = 0
        for count in counts:
            batch = slice(first, first + count)
            assert (hullroutes._walked(grid, starts[batch], ends[batch], 16) == expected[batch]).all()
            first += count
            calls += 1
    # The unpadded reference calls above compile per shape; count only the padded ones.
    hullroutes._walk_links.clear_cache()  # ty: ignore[missing-attribute]
    for nx, ny in [(40, 60), (55, 61), (90, 130), (101, 77), (150, 200), (33, 250)]:
        for count in counts:
            starts = np.zeros((count, 3), np.float32)
            starts[:, :2] = 100.0
            hullroutes._walked(_flat_grid(nx, ny, 3), starts, starts + 8.0, 16)
    assert calls == 36
    compiled = hullroutes._walk_links._cache_size()  # ty: ignore[missing-attribute]
    assert compiled <= 1


def test_walk_inputs_reach_the_device_without_a_compile_per_shape(caplog: pytest.LogCaptureFixture) -> None:
    # Odd sizes no other test uses, so a compile of a copy to the device would be new here.
    shapes = [(43, 67), (59, 71), (97, 131), (103, 79)]
    with jax.log_compiles(), caplog.at_level(logging.DEBUG):
        for k, (nx, ny) in enumerate(shapes):
            starts = np.full((k + 3, 3), 100.0, np.float32)
            starts[:, 2] = 0.0
            grid = _flat_grid(nx, ny, 3)
            hullroutes._walked(grid, starts, starts + 8.0, 16)
            hullroutes._standing(grid, starts)
    staged = [r for r in caplog.records if "jit(stage)" in r.getMessage()]
    assert staged == []


def test_a_stale_stamp_is_logged_once_with_what_differs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    source = _yard("yard_coop")
    assert source.mesh is not None
    with_hull_links(source.sim, source.mesh, tmp_path)
    path = hull_links_path(tmp_path, "yard_coop")
    path.write_text(
        path.read_text(encoding="utf-8").replace(f'"version": {hullroutes.SCHEMA_VERSION}', '"version": 0'),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="mapgen.sim.hullroutes"):
        with_hull_links(source.sim, source.mesh, tmp_path)
    stale = [r.getMessage() for r in caplog.records if " is stale " in r.getMessage()]
    assert len(stale) == 1
    assert "yard_coop" in stale[0]
    assert "version" in stale[0]


def test_maps_built_in_several_processes_match_a_serial_build_and_are_kept(tmp_path: Path) -> None:
    first, second = _yard("yard_coop"), _yard("court_coop")
    assert first.mesh is not None
    assert second.mesh is not None
    sources = {"yard_coop": (first.sim, first.mesh), "court_coop": (second.sim, second.mesh)}
    many = hullroutes.with_hull_links_many(sources, tmp_path, processes=2)
    for name, (sim, mesh) in sources.items():
        assert many[name].blocked_links == with_hull_links(sim, mesh).blocked_links
        assert hull_links_path(tmp_path, name).is_file()


def test_the_worker_count_is_bounded_by_the_builds_and_never_below_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(hullroutes.WORKERS_CAP_ENV, raising=False)
    assert hullroutes.worker_count(1) == 1
    assert hullroutes.worker_count(0) == 1
    assert 1 <= hullroutes.worker_count(1000) <= (os.cpu_count() or 1)
    assert hullroutes.worker_count(1000, memory_per_worker=1 << 62) == 1


def _limits(folder: Path, memory_max: str, cpu_max: str, *, current: int = 0, available: int = 64 << 30) -> Path:
    """A fake cgroup folder and `/proc/meminfo` of a node with `available` bytes free."""
    folder.mkdir(exist_ok=True)
    (folder / "memory.max").write_text(f"{memory_max}\n")
    (folder / "memory.current").write_text(f"{current}\n")
    (folder / "cpu.max").write_text(f"{cpu_max}\n")
    (folder / "meminfo").write_text(f"MemTotal: {available // 512} kB\nMemAvailable: {available // 1024} kB\n")
    return folder


@pytest.fixture
def thirty_two_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process may run on 32 CPUs, whatever the machine running the test has."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(32)), raising=False)
    monkeypatch.setattr(hullroutes, "SYSFS_CPU", Path("/nonexistent"))
    monkeypatch.delenv(hullroutes.WORKERS_CAP_ENV, raising=False)


def test_hardware_threads_of_one_core_count_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    for cpu, siblings in enumerate(["0,2", "1,3", "0,2", "1,3"]):
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(siblings + "\n", encoding="ascii")
    assert hullroutes.physical_cores(tmp_path) == 2
    # An affinity of one thread per core counts every CPU.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1}, raising=False)
    assert hullroutes.physical_cores(tmp_path) == 2
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 2}, raising=False)
    assert hullroutes.physical_cores(tmp_path) == 1


@pytest.mark.usefixtures("thirty_two_cpus")
def test_the_worker_count_never_goes_above_the_environment_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gib = 1 << 30
    folder = _limits(tmp_path, "max", "max", available=64 * gib)
    assert hullroutes.worker_count(100, gib, folder, folder / "meminfo") == 32
    monkeypatch.setenv(hullroutes.WORKERS_CAP_ENV, "3")
    assert hullroutes.worker_count(100, gib, folder, folder / "meminfo") == 3
    monkeypatch.setenv(hullroutes.WORKERS_CAP_ENV, "40")
    assert hullroutes.worker_count(100, gib, folder, folder / "meminfo") == 32
    monkeypatch.setenv(hullroutes.WORKERS_CAP_ENV, "1")
    assert hullroutes.worker_count(100, gib, folder, folder / "meminfo") == 1


@pytest.mark.usefixtures("thirty_two_cpus")
def test_the_worker_count_follows_the_cgroup_memory_limit_and_cpu_quota(tmp_path: Path) -> None:
    gib = 1 << 30
    # 6 GiB left under the limit holds two 3 GiB workers, though the node has 64 GiB free and 32 CPUs.
    folder = _limits(tmp_path, str(7 * gib), "800000 100000", current=gib)
    assert hullroutes.worker_count(100, 3 * gib, folder, folder / "meminfo") == 2
    folder = _limits(tmp_path, str(10 * gib), "800000 100000", current=gib)
    assert hullroutes.worker_count(100, 3 * gib, folder, folder / "meminfo") == 3
    # Without a memory limit the CPU quota of two CPUs bounds the count.
    folder = _limits(tmp_path, "max", "200000 100000")
    assert hullroutes.worker_count(100, 1, folder, folder / "meminfo") == 2
    # The node's free memory still bounds it when it is below the cgroup's limit.
    folder = _limits(tmp_path, str(10 * gib), "max", available=4 * gib)
    assert hullroutes.worker_count(100, 3 * gib, folder, folder / "meminfo") == 1


@pytest.mark.usefixtures("thirty_two_cpus")
@pytest.mark.parametrize(
    ("memory_max", "cpu_max", "current"),
    [
        ("1048576", "max 100000", 0),
        ("1048576", "1000 100000", 0),
        (str(1 << 30), "max", 2 << 30),
        ("max", "0 100000", 0),
        ("0", "garbage", 0),
    ],
)
def test_the_pool_has_at_least_one_worker_under_a_tight_cgroup(
    tmp_path: Path, memory_max: str, cpu_max: str, current: int
) -> None:
    folder = _limits(tmp_path, memory_max, cpu_max, current=current)
    assert hullroutes.worker_count(4, 3 << 30, folder, folder / "meminfo") == 1


def test_pool_workers_are_single_threaded_and_the_environment_is_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("JAX_PLATFORMS", "gpu")  # the parent is accelerated
    with hullroutes._worker_environment():
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            assert os.environ[name] == "1"
        assert "intra_op_parallelism_threads=1" in os.environ["XLA_FLAGS"]
        assert "--xla_cpu_multi_thread_eigen=false" in os.environ["XLA_FLAGS"]
        assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert "OMP_NUM_THREADS" not in os.environ
    assert os.environ["JAX_PLATFORMS"] == "gpu"


def test_device_workers_keep_the_accelerator_and_take_a_capped_share_of_its_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    with hullroutes._worker_environment(device=24 * 1024**3):
        assert os.environ["JAX_PLATFORMS"] == "cuda"
        assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
        # One GiB of a 24 GiB device.
        assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.0417"
        assert os.environ["OMP_NUM_THREADS"] == "1"
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ


class _Pool:
    """A stand-in for the process pool that builds in this process and keeps the worker count and environment."""

    seen: ClassVar[list[tuple[int, str | None]]] = []

    def __init__(self, workers: int, **_: object) -> None:
        _Pool.seen.append((workers, os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION")))

    def __enter__(self) -> _Pool:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def submit(self, job: Any, *args: Any) -> Any:
        from concurrent.futures import Future  # noqa: PLC0415

        done: Future[Any] = Future()
        done.set_result(job(*args))
        return done


@pytest.mark.parametrize(
    ("device", "maps", "workers", "fraction"),
    [
        # 6 GiB at 1.5 GiB a process (its share and the driver's context).
        (24 * 1024**3, 6, 4, "0.0417"),
        (24 * 1024**3, 3, 3, "0.0417"),
        # A device smaller than the budget holds fewer.
        (3 * 1024**3, 6, 2, "0.3333"),
        # A device that does not tell its memory builds in one process.
        (None, 6, 1, None),
    ],
)
def test_on_an_accelerator_the_maps_are_built_by_as_many_processes_as_its_memory_budget_holds(  # noqa: PLR0917
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: int | None, maps: int, workers: int, fraction: str | None
) -> None:
    yard = _yard("yard_coop")
    assert yard.mesh is not None
    names = [f"map{k}_coop" for k in range(maps)]
    sources = {name: (replace(yard.sim, map_name=name), yard.mesh) for name in names}
    monkeypatch.setattr(hullroutes, "worker_count", lambda *_: 16)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(hullroutes, "device_bytes", lambda: device)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    _Pool.seen = []
    monkeypatch.setattr(hullroutes, "ProcessPoolExecutor", _Pool)
    # The links do not matter here, and a real build of each of the maps takes about 2 s.
    monkeypatch.setattr(hullroutes, "blocked_links", lambda *_, **__: frozenset(THROUGH_CRATE))
    built = hullroutes.with_hull_links_many(sources, tmp_path)
    assert sorted(built) == names
    assert all(sim.blocked_links == frozenset(THROUGH_CRATE) for sim in built.values())
    assert _Pool.seen == ([] if workers == 1 else [(workers, fraction)])
    assert all(hull_links_path(tmp_path, name).is_file() for name in names)


class _ExhaustedPool(_Pool):
    """A pool whose worker for the map named in `broken` fails the way an accelerator out of memory does."""

    broken: ClassVar[str] = ""

    def submit(self, job: Any, *args: Any) -> Any:
        from concurrent.futures import Future  # noqa: PLC0415

        if args[0].map_name == _ExhaustedPool.broken:
            done: Future[Any] = Future()
            done.set_exception(RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 289.00MiB"))
            return done
        return super().submit(job, *args)


def test_a_map_whose_worker_runs_out_of_device_memory_is_built_in_this_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yard, court = _yard("yard_coop"), _yard("court_coop")
    assert yard.mesh is not None
    assert court.mesh is not None
    sources = {"yard_coop": (yard.sim, yard.mesh), "court_coop": (court.sim, court.mesh)}
    _ExhaustedPool.broken = "court_coop"
    monkeypatch.setattr(hullroutes, "ProcessPoolExecutor", _ExhaustedPool)
    built = hullroutes.with_hull_links_many(sources, tmp_path, processes=2)
    assert sorted(built) == ["court_coop", "yard_coop"]
    assert built["court_coop"].blocked_links == with_hull_links(court.sim, court.mesh).blocked_links
    assert hull_links_path(tmp_path, "court_coop").is_file()


def test_a_failed_map_leaves_the_files_of_the_maps_that_finished_and_a_second_call_reads_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good, broken = _yard("yard_coop"), _yard("court_coop")
    assert good.mesh is not None
    assert broken.mesh is not None
    # A link to an area the map does not have fails the build of that map in its worker.
    edges = [*broken.sim.edges, replace(broken.sim.edges[0], target=999_999)]
    sources = {"yard_coop": (good.sim, good.mesh), "court_coop": (replace(broken.sim, edges=tuple(edges)), broken.mesh)}
    with pytest.raises(SimMapError):
        hullroutes.with_hull_links_many(sources, tmp_path, processes=2)
    assert hull_links_path(tmp_path, "yard_coop").is_file()
    assert not hull_links_path(tmp_path, "court_coop").exists()

    def refuse(*_: object, **__: object) -> frozenset[tuple[int, int]]:
        raise AssertionError("a finished map was built again")

    monkeypatch.setattr(hullroutes, "blocked_links", refuse)
    again = hullroutes.with_hull_links_many({"yard_coop": sources["yard_coop"]}, tmp_path)
    assert again["yard_coop"].blocked_links == with_hull_links(good.sim, good.mesh, tmp_path).blocked_links


def _read_yard(map_path: Path, mesh_path: Path) -> tuple[SimMap, CollisionMesh]:
    from mapgen.sim.map import read_sim_map  # noqa: PLC0415
    from mapgen.sim.regions import read_mesh  # noqa: PLC0415

    (map_path.parent / f"{map_path.name}.read").write_text("read", encoding="utf-8")
    return read_sim_map(map_path), read_mesh(mesh_path)


def test_workers_that_read_their_own_map_give_the_links_of_maps_passed_to_them(tmp_path: Path) -> None:
    from mapgen.sim.map import write_sim_map  # noqa: PLC0415

    folder = tmp_path / "export"
    folder.mkdir()
    sources, files = {}, {}
    for name in ("yard_coop", "court_coop"):
        source = _yard(name)
        assert source.mesh is not None
        map_path = write_sim_map(source.sim, folder)
        write_mesh(folder / f"{name}.simmesh.npz", source.mesh)
        sources[name] = _read_yard(map_path, folder / f"{name}.simmesh.npz")
        files[name] = (map_path, folder / f"{name}.simmesh.npz")
    for marker in folder.glob("*.read"):
        marker.unlink()  # the parent read the maps above; only the workers' reads remain
    from_files = hullroutes.with_hull_links_many(sources, tmp_path / "a", processes=2, files=files, load=_read_yard)
    assert sorted(p.name for p in folder.glob("*.read")) == [
        "court_coop.simmap.json.read",
        "yard_coop.simmap.json.read",
    ]
    passed = hullroutes.with_hull_links_many(sources, tmp_path / "b", processes=2)
    for name in sources:
        assert from_files[name].blocked_links == passed[name].blocked_links
        assert hull_links_path(tmp_path / "a", name).read_bytes() == hull_links_path(tmp_path / "b", name).read_bytes()


@pytest.mark.usefixtures("thirty_two_cpus")
def test_the_worker_count_is_bounded_by_the_physical_cores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hullroutes, "physical_cores", lambda: 16)
    folder = _limits(tmp_path, "max", "max", available=64 << 30)
    assert hullroutes.worker_count(100, 1 << 30, folder, folder / "meminfo") == 16


def test_each_map_in_the_pool_gets_a_fresh_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    yard, court = _yard("yard_coop"), _yard("court_coop")
    assert yard.mesh is not None
    assert court.mesh is not None
    sources = {"yard_coop": (yard.sim, yard.mesh), "court_coop": (court.sim, court.mesh)}
    pools: list[dict[str, object]] = []
    real = ProcessPoolExecutor

    def recording(*args: Any, **kwargs: Any) -> Any:
        pools.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(hullroutes, "ProcessPoolExecutor", recording)
    hullroutes.with_hull_links_many(sources, tmp_path, processes=2)
    assert [pool.get("max_tasks_per_child") for pool in pools] == [1]


@pytest.mark.usefixtures("thirty_two_cpus")
def test_the_default_pool_leaves_each_worker_room_for_the_largest_measured_map(tmp_path: Path) -> None:
    gib = 1 << 30
    # A worker building the heaviest map measured on the CPU peaked at 2.24 GiB; each one is given 2.75 GiB.
    folder = _limits(tmp_path, "max", "800000 100000", available=16 * gib)
    assert hullroutes.worker_count(100, cgroup=folder, meminfo=folder / "meminfo") == 5
    folder = _limits(tmp_path, "max", "800000 100000", available=11 * gib)
    assert hullroutes.worker_count(100, cgroup=folder, meminfo=folder / "meminfo") == 4
    folder = _limits(tmp_path, "max", "800000 100000", available=11 * gib - 1024)
    assert hullroutes.worker_count(100, cgroup=folder, meminfo=folder / "meminfo") == 3


def _walk_cases() -> list[tuple[tuple[Any, ...], Any, Any, int]]:
    """Walks on fields of several shapes, origins, walls and strides, some through a wall and some clear."""
    rng = np.random.default_rng(11)
    jobs: list[tuple[tuple[Any, ...], Any, Any, int]] = []
    for k, (nx, ny, strides) in enumerate([(40, 60, 16), (55, 61, 16), (40, 60, 16), (90, 130, 32), (33, 70, 16)]):
        floors, free, _ = _flat_grid(nx, ny, wall_column=nx // 2)
        origin = np.array([100.0 * k - 50.0, -30.0 * k], np.float32)
        count = 3 + 2 * k
        starts = np.zeros((count, 3), np.float32)
        starts[:, 0] = origin[0] + rng.uniform(20, 8 * nx - 20, count)
        starts[:, 1] = origin[1] + rng.uniform(20, 8 * ny - 20, count)
        ends = starts + np.array([40.0, 8.0, 0.0], np.float32) * rng.choice([-1.0, 1.0], (count, 1)).astype(np.float32)
        jobs.append(((floors, free, origin), starts, ends, strides))
    return jobs


@pytest.mark.parametrize("cap", [1, 1 << 30])
def test_walks_of_many_fields_in_one_call_match_walks_one_field_at_a_time(
    cap: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hullroutes, "_stack_bytes", lambda: cap)
    jobs = _walk_cases()
    expected = [hullroutes._walked(*job) for job in jobs]
    assert any(e.any() for e in expected)
    assert any((~e).any() for e in expected)
    got = hullroutes._walk_jobs(jobs)
    assert [g.tolist() for g in got] == [e.tolist() for e in expected]


def test_fields_of_one_shape_and_strides_are_walked_in_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hullroutes, "_stack_bytes", lambda: 1 << 30)
    calls = []
    real = hullroutes._walk_stacked

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["strides"])
        return real(*args, **kwargs)

    monkeypatch.setattr(hullroutes, "_walk_stacked", counting)
    hullroutes._walk_jobs(_walk_cases())
    # Four of the fields pad to one shape and take 16 strides; the fifth takes 32.
    assert sorted(calls) == [16, 32]


def _hits(count: int) -> hullfield.FieldHits:
    """Field hits with `count` hits on one grid point, each on its own flat face."""
    return hullfield.FieldHits(
        np.zeros(2, np.float32),
        2,
        2,
        np.zeros(count, np.int64),
        np.arange(count, dtype=np.int64),
        -np.arange(count, dtype=np.float64) * 100.0,
        np.ones(count, np.int64),
        np.ones(count, np.bool_),
    )


@pytest.mark.parametrize(("limit", "sizes"), [(0, [1, 1, 1, 1]), (5, [2, 2]), (8, [3, 1]), (1 << 30, [4])])
def test_a_batch_of_fields_to_fill_ends_once_it_reaches_the_hit_limit(
    monkeypatch: pytest.MonkeyPatch, limit: int, sizes: list[int]
) -> None:
    monkeypatch.setattr(hullroutes, "_fill_hits", lambda: limit)
    batches: list[int] = []
    real = hullfield.fields_from_hits

    def counting(parts: Any) -> Any:
        batches.append(len(parts))
        return real(parts)

    monkeypatch.setattr(hullfield, "fields_from_hits", counting)
    parts = [_hits(3) for _ in range(4)]
    fields = hullroutes._fields(parts)
    assert batches == sizes
    for field, part in zip(fields, parts, strict=True):
        assert np.array_equal(field.floors, real([part])[0].floors)


class _Device:
    def __init__(self, stats: dict[str, int] | None) -> None:
        self.stats = stats

    def memory_stats(self) -> dict[str, int] | None:
        return self.stats


@pytest.mark.parametrize(
    ("stats", "fraction", "expected"),
    [
        ({"bytes_limit": 18 * 1024**3}, None, 24 * 1024**3),
        ({"bytes_limit": 12 * 1024**3}, "0.5", 24 * 1024**3),
        ({}, None, None),
        (None, None, None),
    ],
)
def test_the_device_memory_is_its_limit_over_the_share_this_process_takes(
    monkeypatch: pytest.MonkeyPatch, stats: dict[str, int] | None, fraction: str | None, expected: int | None
) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "devices", lambda: [_Device(stats)])
    if fraction is None:
        monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    else:
        monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", fraction)
    assert hullroutes.device_bytes() == expected


def _yard_of_no_hull_crates(name: str) -> tuple[SimMap, CollisionMesh]:
    """The yard with every crate flagged as a surface a player falls through (the ground is a box of 12 faces)."""
    source = _yard(name)
    assert source.mesh is not None
    mesh = source.mesh
    flagged = np.arange(len(mesh.faces)) >= 12
    return source.sim, CollisionMesh(mesh.vertices, mesh.faces, no_floor_faces=flagged)


def test_no_link_is_blocked_by_a_crate_a_player_falls_through() -> None:
    sim, mesh = _yard_of_no_hull_crates("yard_coop")
    assert with_hull_links(sim, mesh).blocked_links == frozenset()


def test_stored_links_are_not_read_for_the_same_mesh_with_other_faces_a_player_falls_through(tmp_path: Path) -> None:
    sim, mesh = _yard_of_no_hull_crates("yard_coop")
    solid = CollisionMesh(mesh.vertices, mesh.faces)
    assert set(THROUGH_CRATE) <= with_hull_links(sim, solid, tmp_path).blocked_links
    assert with_hull_links(sim, mesh, tmp_path).blocked_links == frozenset()


def _walled_pair(*doors: SimDoor) -> tuple[SimMap, CollisionMesh]:
    # Two rooms 160 units apart with a wall between them: the wall is a door or a breakable in the mesh.
    areas = (_area(0, 0.0, 0.0, 0.0), _area(1, 160.0, 0.0, 0.0))
    edges = tuple(SimEdge(a, b, 160.0, 1.0, "walk") for a, b in ((0, 1), (1, 0)))
    stage = SimStage(0, SimObjective("cache", (160.0, 0.0, 0.0), (1,)), SimZone("spawn", 2, (), (0,)), None)
    sim = SimMap("door_coop", 2, areas, edges, visibility_matrix([0, 1], {0: [1], 1: [0]}), (stage,), doors=doors)
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (76.0, -200.0, 0.0, 84.0, 200.0, 120.0)])
    return sim, mesh


def _door_box(kind: str, **changes: object) -> SimDoor:
    door = SimDoor(1, kind, (76.0, -200.0, 0.0), (84.0, 200.0, 120.0), "touch", False, True, ((0, 1),))
    return replace(door, **changes)


def test_a_door_a_player_opens_or_a_breakable_is_no_wall_to_the_hull_walk() -> None:
    for door in (_door_box("door"), _door_box("door", opening_mode="use"), _door_box("breakable", opening_mode="none")):
        sim, mesh = _walled_pair(door)
        assert cut_off_stages(with_hull_links(sim, mesh)) == []


def test_a_locked_door_or_one_a_script_opens_stays_a_wall_to_the_hull_walk() -> None:
    for door in (_door_box("door", locked=True), _door_box("door", opening_mode="none")):
        sim, mesh = _walled_pair(door)
        assert cut_off_stages(with_hull_links(sim, mesh)) == [0]
    sim, mesh = _walled_pair()
    assert cut_off_stages(with_hull_links(sim, mesh)) == [0]


def test_a_link_out_of_an_area_under_a_shut_door_does_not_lead_through_it() -> None:
    """The first area's centre is under the door, so the walk starts inside it; the link away from the door stays."""
    areas = (_area(0, 78.0, 0.0, 0.0), _area(1, 160.0, 0.0, 0.0), _area(2, 0.0, 0.0, 0.0))
    for door, shut in ((_door_box("door", locked=True), {(0, 1), (1, 0)}), (_door_box("door"), set())):
        sim, mesh = _walled_pair(replace(door, mins=(80.0, -200.0, 0.0), maxs=(88.0, 200.0, 120.0)))
        edges = tuple(SimEdge(a, b, 80.0, 1.0, "walk") for a, b in ((0, 1), (1, 0), (0, 2)))
        sim = replace(sim, areas=areas, edges=edges)
        assert _through_shut_doors(sim, sorted((e.source, e.target) for e in edges)) == shut
        assert shut <= blocked_links(sim, mesh)


def test_a_link_across_an_openable_door_stays_blocked_when_it_also_climbs_too_high() -> None:
    # Beyond the door the floor is 40 units higher: more than a stair step, with or without the door.
    sim, _ = _walled_pair(_door_box("door"))
    sim = replace(sim, areas=(sim.areas[0], _area(1, 160.0, 0.0, 40.0)))
    mesh = _box_mesh(
        [
            (-200.0, -200.0, -20.0, 80.0, 200.0, 0.0),
            (76.0, -200.0, 0.0, 84.0, 200.0, 120.0),
            (84.0, -200.0, -20.0, 400.0, 200.0, 40.0),
        ]
    )
    checked = with_hull_links(sim, mesh)
    assert (0, 1) in checked.blocked_links
    assert cut_off_stages(checked) == [0]


def test_a_ladder_that_is_the_only_way_up_is_in_the_routes() -> None:
    # A platform 100 units high (areas 0 and 1) and the ground (area 2): a ladder is the only link between
    # the ground and the platform, and a wall stands between the two areas' centres.
    spots = ((0.0, 0.0, 100.0), (96.0, 0.0, 100.0), (96.0, 120.0, 0.0))
    areas = tuple(
        SimArea(
            i, (x, y, z), 0, ((x - 40, y - 40, z), (x + 40, y - 40, z), (x + 40, y + 40, z), (x - 40, y + 40, z)), None
        )
        for i, (x, y, z) in enumerate(spots)
    )
    edges = (
        SimEdge(0, 1, 96.0, 1.0, "walk"),
        SimEdge(1, 0, 96.0, 1.0, "walk"),
        SimEdge(1, 2, 220.0, 3.0, "ladder"),
        SimEdge(2, 1, 220.0, 3.0, "ladder"),
    )
    objective = SimObjective("cache", spots[0], (0,))
    stage = SimStage(0, objective, SimZone("spawn", 2, (), (2,)), None)
    every = {i: [0, 1, 2] for i in range(3)}
    sim = SimMap("ladder_coop", 2, areas, edges, visibility_matrix([0, 1, 2], every), (stage,))
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 300.0, 0.0), (-60.0, -60.0, 0.0, 140.0, 60.0, 100.0)])
    checked = with_hull_links(sim, mesh)
    assert not {(1, 2), (2, 1)} & checked.blocked_links
    assert _walk(checked, 2, 0) == [(2, 1), (1, 0)]
    assert cut_off_stages(checked) == []


def test_a_ladder_is_the_way_down_where_the_nav_joins_the_areas_by_a_deadly_drop_too() -> None:

    # Area 2 is 400 units above area 1 and joined to it by a connection, so the nav graph holds a drop down from 2;
    # a ladder joins the same two areas. The drop kills a player, so the way down is the ladder.
    ladder = NavLadder(1, 32.0, (150.0, 50.0, 400.0), (50.0, 50.0, 0.0), 400.0, 0, 2, 0, 0, 0, 1)
    nav = nav_mesh([nav_area(1, 0.0, east=(2,)), nav_area(2, 100.0, 400.0, west=(1,))], (ladder,))
    sim = sim_map_from_parts("ladder_coop", nav, ObjectiveGraph("ladder_coop", None, (), ()))
    kinds = {(e.source, e.target): e.kind for e in sim.edges}
    assert kinds[(2, 1)] == "ladder"
    assert kinds[(1, 2)] == "ladder"


def test_a_kept_simulator_map_from_an_older_build_does_not_match_the_stamp(tmp_path: Path) -> None:
    bsp = tmp_path / "kept.bsp"
    bsp.write_bytes(b"bsp")
    bsp.with_suffix(".nav").write_bytes(b"nav")
    stamp = source_stamp(bsp)
    # The stamp an older build wrote: the same hashes and heights label, and no build revision.
    older = {k: v for k, v in stamp.items() if k != "build"}
    assert stamp != older
    assert stamp["build"] == BUILD_REVISION


def test_a_cut_off_stage_names_the_blocked_links_its_shortest_walk_needs(caplog: pytest.LogCaptureFixture) -> None:
    yard, mesh = _yard_with_area_5_filled()
    spawn = SimZone("spawn", 2, (), (0,))
    objective = SimObjective("cache", (0.0, 0.0, 0.0), (5,))
    sim = replace(yard, stages=(SimStage(0, objective, spawn, None),))
    with caplog.at_level("WARNING", logger="mapgen.sim.hullroutes"):
        checked = with_hull_links(sim, mesh)
    gaps = hullroutes.cut_off_gaps(checked, 0)
    assert gaps
    assert all(link in checked.blocked_links for link in gaps)
    assert gaps[-1][1] == 5
    named = [r.getMessage() for r in caplog.records if "needs the blocked link" in r.getMessage()]
    assert len(named) == len(gaps)
    assert named[-1].startswith("yard_coop stage 0: the shortest walk to the objective needs the blocked link")
    assert hullroutes.cut_off_gaps(sim, 0) == []


def test_stored_links_name_the_blocked_links_of_a_cut_off_stage_without_a_rebuild(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    yard, mesh = _yard_with_area_5_filled()
    spawn = SimZone("spawn", 2, (), (0,))
    objective = SimObjective("cache", (0.0, 0.0, 0.0), (5,))
    sim = replace(yard, stages=(SimStage(0, objective, spawn, None),))
    with caplog.at_level("WARNING", logger="mapgen.sim.hullroutes"):
        with_hull_links(sim, mesh, tmp_path)
    built = [r.getMessage() for r in caplog.records if "needs the blocked link" in r.getMessage()]
    assert built
    caplog.clear()

    def refuse(*args: object, **kwargs: object) -> frozenset[tuple[int, int]]:
        raise AssertionError("the links were built again")

    monkeypatch.setattr(hullroutes, "blocked_links", refuse)
    with caplog.at_level("WARNING", logger="mapgen.sim.hullroutes"):
        with_hull_links(sim, mesh, tmp_path)
    assert [r.getMessage() for r in caplog.records if "needs the blocked link" in r.getMessage()] == built


def _wall_with_a_gap() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    floors = np.full((64, 64, 4), -np.inf, np.float32)
    free = np.zeros((64, 64, 4), np.float32)
    floors[:, :, 0] = 0.0
    free[:, :, 0] = 500.0
    # A wall across the field with a gap at its far end: a hull that heads for a point beyond the wall slides along
    # it and gets round only when the walk is long enough.
    floors[32, :40, 0] = -np.inf
    free[32, :40, 0] = 0.0
    return floors, free, np.zeros(2, np.float32)


def test_a_walk_padded_to_a_power_of_two_gives_the_result_of_the_walk_of_its_own_length() -> None:
    grid = _wall_with_a_gap()
    starts = np.array([[100, 100, 0], [100, 200, 0], [100, 60, 0]], np.float32)
    ends = np.array([[400, 330, 0], [420, 300, 0], [420, 350, 0]], np.float32)
    floors, free, origin = (jnp.asarray(g) for g in grid)
    for strides in (260, 300):
        assert strides & (strides - 1)
        exact = np.asarray(
            hullroutes._walk_links(floors, free, origin, jnp.asarray(starts), jnp.asarray(ends), strides=strides)
        )
        assert (hullroutes._walked(grid, starts, ends, strides) == exact).all()
    # The first link gets round the wall's end only with more moves than 260 (so the padded walk of 512 moves would
    # let it pass), and the third needs fewer.
    short = hullroutes._walked(grid, starts, ends, 260)
    assert short.tolist() == [False, False, True]
    long = np.asarray(hullroutes._walk_links(floors, free, origin, jnp.asarray(starts), jnp.asarray(ends), strides=512))
    assert long.tolist() == [True, False, True]
    assert hullroutes._walked(grid, starts, ends, 300).tolist() == [True, False, True]


def test_walks_of_different_lengths_in_one_power_of_two_share_one_walk_program() -> None:
    hullroutes._walk_links.clear_cache()  # ty: ignore[missing-attribute]
    grid = _flat_grid(60, 60, wall_column=59)
    for length in (150.0, 170.0, 190.0, 210.0, 230.0, 250.0):
        centers = np.array([[100.0, 100.0, 0.0], [100.0 + length, 100.0, 0.0]], np.float32)
        passed = hullroutes.passable_links(grid, centers, [(0, 1), (1, 0)])
        assert passed.tolist() == [True, True]
    assert hullroutes._walk_links._cache_size() == 1  # ty: ignore[missing-attribute]


def test_the_planned_memory_of_a_build_grows_with_the_mesh_and_covers_the_measured_peaks() -> None:
    gib = 1 << 30
    assert hullroutes.build_bytes(0) == 11 * gib // 4
    assert hullroutes.build_bytes(1000) == 11 * gib // 4
    # A map of 340k faces peaked at 7.3 GB; the three biggest, at about 10 GB.
    assert hullroutes.build_bytes(340_000) >= 7.3e9
    assert hullroutes.build_bytes(480_000) >= 10e9
    assert hullroutes.build_bytes(480_000) > hullroutes.build_bytes(340_000)


@pytest.mark.usefixtures("thirty_two_cpus")
def test_the_default_pool_plans_few_workers_for_a_map_with_many_faces(tmp_path: Path) -> None:
    gib = 1 << 30
    folder = _limits(tmp_path, "max", "800000 100000", available=24 * gib)
    big = hullroutes.build_bytes(480_000)
    assert hullroutes.worker_count(100, big, folder, folder / "meminfo") == 2
    assert hullroutes.worker_count(100, cgroup=folder, meminfo=folder / "meminfo") >= 8


def test_the_hits_are_sorted_without_the_device() -> None:
    # A rounded -0.0 and 0.0 are one height: the faces then order the two hits.
    rays = np.zeros(2, np.int64)
    faces = np.array([1, 0], np.int64)
    steps = np.zeros(2, np.int64)
    heights = np.array([-0.0004, 0.0004])
    assert hullfield._hit_order(rays, faces, steps, heights).tolist() == [1, 0]


def test_the_build_gives_its_memory_back_after_a_group_of_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    walk = hullroutes._walk_tiles

    def counted_walk(tiles: list[Any], *args: Any, **kwargs: Any) -> None:
        assert tiles
        walk(tiles, *args, **kwargs)
        assert not tiles
        calls.append("walk")

    monkeypatch.setattr(hullroutes, "_walk_tiles", counted_walk)
    monkeypatch.setattr(hullroutes, "trim_heap", lambda: calls.append("trim"))
    yard = _yard("yard_coop")
    assert yard.mesh is not None
    hullroutes.with_hull_links(yard.sim, yard.mesh)
    assert calls.count("walk") == 1  # the yard is one group
    assert calls[calls.index("walk") - 1] == "trim"


def test_a_yard_builds_its_links_within_a_generous_time() -> None:
    yard = _yard("yard_coop")
    assert yard.mesh is not None
    hullroutes.with_hull_links(yard.sim, yard.mesh)  # compiles the programs
    start = time.perf_counter()
    hullroutes.with_hull_links(yard.sim, yard.mesh)
    assert time.perf_counter() - start < 20.0


@pytest.mark.parametrize("name", ["yard_coop", "court_coop"])
def test_the_hull_files_of_the_fixture_yards_equal_the_files_built_before_the_host_sort(
    name: str, tmp_path: Path
) -> None:
    yard = _yard(name)
    assert yard.mesh is not None
    hullroutes.with_hull_links(yard.sim, yard.mesh, tmp_path)
    stored = Path(__file__).parents[1] / "fixtures" / "hull_links" / f"{name}.simhull.json"
    assert hull_links_path(tmp_path, name).read_bytes() == stored.read_bytes()


def test_tight_tile_plan_preserves_grid_phase_and_covers_area_corners() -> None:
    src = SimArea(
        id=1,
        center=(120.0, -40.0, 0.0),
        corners=((90.0, -80.0, 0.0), (150.0, -80.0, 0.0), (150.0, 0.0, 0.0), (90.0, 0.0, 0.0)),
        attributes=0,
        place="",
    )
    dst = SimArea(
        id=2,
        center=(260.0, 30.0, 0.0),
        corners=((150.0, -10.0, 0.0), (310.0, -10.0, 0.0), (310.0, 70.0, 0.0), (150.0, 70.0, 0.0)),
        attributes=0,
        place="",
    )
    starts = np.array([src.center], dtype=np.float32)
    ends = np.array([dst.center], dtype=np.float32)
    tiles = {(0, -1, 0, 0): [0]}
    plan = hullroutes._tile_plan(starts, ends, tiles, sources=[src], targets=[dst])
    assert len(plan) == 1
    _, strides, reach, box, _ = plan[0]
    assert box[0] % hullfield.CELL == 0.0
    assert box[1] % hullfield.CELL == 0.0
    assert box[2] % hullfield.CELL == 0.0
    assert box[3] % hullfield.CELL == 0.0
    origin, _, _ = hullfield._grid(box, hullfield.CELL)
    assert origin[0] % hullfield.CELL == hullfield.CELL - 0.5
    assert origin[1] % hullfield.CELL == hullfield.CELL - 0.5
    # Covers all area corners and link centers with at least PAD margin, while strictly tighter than full TILE+reach.
    all_xy = np.asarray([*src.corners, *dst.corners, src.center, dst.center], dtype=np.float64)[:, :2]
    assert box[0] <= all_xy[:, 0].min() - hullfield.PAD
    assert box[1] <= all_xy[:, 1].min() - hullfield.PAD
    assert box[2] >= all_xy[:, 0].max() + hullfield.PAD
    assert box[3] >= all_xy[:, 1].max() + hullfield.PAD
    old_box = np.array([-reach, -hullroutes.TILE - reach, hullroutes.TILE + reach, reach])
    assert (box[2] - box[0]) * (box[3] - box[1]) < (old_box[2] - old_box[0]) * (old_box[3] - old_box[1])
    assert strides >= 2


def test_batch_requests_by_cells_respects_cell_and_box_budgets() -> None:
    small = (np.array([0.0, 0.0, 64.0, 64.0], dtype=np.float64), (-32.0, 128.0))
    medium = (np.array([0.0, 0.0, 2000.0, 2000.0], dtype=np.float64), (-32.0, 128.0))
    huge = (np.array([0.0, 0.0, 6000.0, 6000.0], dtype=np.float64), (-32.0, 128.0))
    # 262 small boxes should split at max_boxes=256 into [256, 6].
    small_batches = hullroutes._batch_requests_by_cells([small] * 262)
    assert [len(b) for b in small_batches] == [256, 6]
    # Mixed medium + huge boxes: medium is ~63k cells (8 fit in 512k), huge is ~564k cells (solo batch).
    mixed = [*([medium] * 9), huge, small, small]
    batches = hullroutes._batch_requests_by_cells(mixed)
    assert sum(len(b) for b in batches) == len(mixed)
    assert [len(b) for b in batches] == [8, 1, 1, 2]
    for b in batches:
        total = sum(
            hullfield._grid(req[0], hullfield.CELL)[1] * hullfield._grid(req[0], hullfield.CELL)[2] for req in b
        )
        assert len(b) <= hullroutes._GPU_BATCH_MAX_BOXES
        if len(b) > 1:
            assert total <= hullroutes._GPU_BATCH_MAX_CELLS


def test_walk_tiles_caches_portals_and_uses_pad_for_shifted_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    yard = _yard("court_coop")
    assert yard.mesh is not None
    portal_calls: dict[tuple[int, int], int] = {}
    orig_portals = hullroutes._portals

    def counted_portals(source: SimArea, target: SimArea) -> list[tuple[np.ndarray, np.ndarray]]:
        key = (source.id, target.id)
        portal_calls[key] = portal_calls.get(key, 0) + 1
        return orig_portals(source, target)

    monkeypatch.setattr(hullroutes, "_portals", counted_portals)
    hullroutes.blocked_links(yard.sim, yard.mesh, exact=False)
    assert portal_calls
    assert max(portal_calls.values()) == 1


def test_gpu_path_skips_inner_loop_gc_and_trim_heap(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import _hullfield_gpu  # noqa: PLC0415

    yard = _yard("yard_coop")
    assert yard.mesh is not None
    gc_calls: list[str] = []
    trim_calls: list[str] = []
    monkeypatch.setattr(hullroutes.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(hullfield, "gpu_hullfield_available", lambda: False)
    monkeypatch.setattr(_hullfield_gpu, "gpu_hullfield_available", lambda: False)
    monkeypatch.setattr(hullroutes.gc, "collect", lambda: gc_calls.append("gc"))
    monkeypatch.setattr(hullroutes, "trim_heap", lambda: trim_calls.append("trim"))
    tris = hullfield.mesh_triangles(yard.mesh)
    req = (np.array([-64.0, -64.0, 64.0, 64.0], dtype=np.float64), (-32.0, 128.0))
    hullroutes._grids_for_requests(tris, [req] * 65)
    assert gc_calls == []
    assert trim_calls == []


def test_plane_height_and_portals_match_lstsq_exact_parity() -> None:
    """Closed-form `_plane_height` and `_portals` match `np.linalg.lstsq` across tilted, large-offset, and
    degenerate corner sets."""
    rng = np.random.default_rng(42)

    def ref_plane_height(corners: np.ndarray, x: float, y: float) -> float:
        design = np.column_stack([corners[:, 0], corners[:, 1], np.ones(len(corners))])
        coef, *_ = np.linalg.lstsq(design, corners[:, 2], rcond=None)
        height = float(coef[0] * x + coef[1] * y + coef[2])
        return height if np.isfinite(height) else float(corners[:, 2].mean())

    cases = [
        # Tilted rectangle at large world coordinates.
        np.array(
            [[4000.0, -3000.0, 12.5], [4128.0, -3000.0, 20.5], [4128.0, -2872.0, 28.0], [4000.0, -2872.0, 19.0]],
            dtype=np.float64,
        ),
        # Non-axis-aligned quad with noisy z.
        np.column_stack([rng.uniform(-500.0, 500.0, 4), rng.uniform(-500.0, 500.0, 4), rng.uniform(-64.0, 128.0, 4)]),
        # Degenerate collinear corners (rank 1).
        np.array([[10.0, 20.0, 5.0], [30.0, 20.0, 15.0], [50.0, 20.0, 25.0], [70.0, 20.0, 35.0]], dtype=np.float64),
        # Single repeated point (rank 0).
        np.array([[10.0, 20.0, 7.5]] * 4, dtype=np.float64),
    ]
    for corners in cases:
        for px, py in [(float(corners[:, 0].mean()), float(corners[:, 1].mean())), (4064.0, -2936.0), (25.0, 20.0)]:
            got = hullroutes._plane_height(corners, px, py)
            ref = ref_plane_height(corners, px, py)
            assert abs(got - ref) <= 1e-11

    # Verify `_portals` matches reference per-fraction `_plane_height` bit-for-bit in float32.
    c_src = ((0.0, 0.0, 0.0), (128.0, 0.0, 8.0), (128.0, 128.0, 16.0), (0.0, 128.0, 4.0))
    c_dst = ((128.0, 0.0, 6.0), (256.0, 0.0, 10.0), (256.0, 128.0, 22.0), (128.0, 128.0, 14.0))
    src = SimArea(id=1, center=(64.0, 64.0, 7.0), corners=c_src, attributes=0, place="", hiding_spots=())
    dst = SimArea(id=2, center=(192.0, 64.0, 13.0), corners=c_dst, attributes=0, place="", hiding_spots=())
    portals = hullroutes._portals(src, dst)
    assert len(portals) == len(hullroutes._PORTAL_FRACTIONS)
    a_np, b_np = np.asarray(c_src, np.float64), np.asarray(c_dst, np.float64)
    for (here, there), frac in zip(portals, hullroutes._PORTAL_FRACTIONS, strict=True):
        expected_y = 128.0 * frac
        assert np.allclose(here, [128.0, expected_y, ref_plane_height(a_np, 128.0, expected_y)], rtol=0.0, atol=1e-5)
        assert np.allclose(there, [128.0, expected_y, ref_plane_height(b_np, 128.0, expected_y)], rtol=0.0, atol=1e-5)


def test_whole_map_field_skips_sightfield_and_matches_walked_on_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_whole_map_field` must never build a `SightField`, caches per mesh, and matches `build_field` parity."""
    from mapgen.sim import sightfield  # noqa: PLC0415

    yard = _yard("yard_coop")
    assert yard.mesh is not None
    triangles = hullfield.mesh_triangles(yard.mesh)

    def _forbid_sight(*args: object, **kwargs: object) -> object:
        raise AssertionError("build_sight_field must not be called by _whole_map_field")

    monkeypatch.setattr(sightfield, "build_sight_field", _forbid_sight)
    grid1 = hullroutes._whole_map_field(triangles, yard.sim)
    grid2 = hullroutes._whole_map_field(triangles, yard.sim)
    assert grid1 is grid2

    # Compare `_walked_on_map` against reference `fields_from_hits` whole-map grid.
    box, span = hullroutes.map_extent(yard.sim)
    ref_field = hullfield.fields_from_hits([hullfield.field_hits(triangles, box, span)])[0]
    links = frozenset((e.source, e.target) for e in yard.sim.edges[:8] if e.kind != "ladder")
    got = hullroutes._walked_on_map(triangles, yard.sim, links)
    areas = {a.id: a for a in yard.sim.areas}
    pairs = sorted(links)
    ref_good = hullroutes._arrive(
        (ref_field.floors, ref_field.free, ref_field.origin), [(areas[a], areas[b]) for a, b in pairs]
    )
    ref = frozenset(p for p, ok in zip(pairs, ref_good, strict=True) if ok)
    assert got == ref


def test_arrive_batches_standing_points_and_matches_per_area_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_arrive` batches off-centre `_standing_points` checks via `_standing_jobs` instead of per-area calls."""
    # Floor at z=0 with a narrow pillar over two area centres so both centres cannot stand, forcing off-centre search.
    mesh = _box_mesh(
        [
            (-256.0, -256.0, -16.0, 256.0, 256.0, 0.0),
            (-10.0, -10.0, 0.0, 10.0, 10.0, 128.0),  # blocks centre (0, 0)
            (118.0, -10.0, 0.0, 138.0, 10.0, 128.0),  # blocks centre (128, 0)
        ]
    )
    box = np.array([-200.0, -200.0, 240.0, 200.0], dtype=np.float64)
    field = hullfield.fields_from_hits([hullfield.field_hits(hullfield.mesh_triangles(mesh), box, (-32.0, 160.0))])[0]
    grid = (field.floors, field.free, field.origin)

    a1 = SimArea(
        id=1,
        center=(0.0, 0.0, 0.0),
        corners=((-64.0, -64.0, 0.0), (64.0, -64.0, 0.0), (64.0, 64.0, 0.0), (-64.0, 64.0, 0.0)),
        attributes=0,
        place="",
        hiding_spots=(),
    )
    a2 = SimArea(
        id=2,
        center=(128.0, 0.0, 0.0),
        corners=((64.0, -64.0, 0.0), (192.0, -64.0, 0.0), (192.0, 64.0, 0.0), (64.0, 64.0, 0.0)),
        attributes=0,
        place="",
        hiding_spots=(),
    )
    a3 = SimArea(
        id=3,
        center=(64.0, 128.0, 0.0),
        corners=((0.0, 64.0, 0.0), (128.0, 64.0, 0.0), (128.0, 192.0, 0.0), (0.0, 192.0, 0.0)),
        attributes=0,
        place="",
        hiding_spots=(),
    )
    links = [(a1, a2), (a2, a3), (a1, a3)]

    standing_job_calls: list[int] = []
    orig_standing_jobs = hullroutes._standing_jobs

    def _spy_standing_jobs(jobs: list[tuple[tuple[object, ...], np.ndarray]]) -> list[np.ndarray]:
        standing_job_calls.append(len(jobs))
        return orig_standing_jobs(jobs)

    def _forbid_single_standing_points(*args: object, **kwargs: object) -> object:
        raise AssertionError(
            "_arrive must batch off-centre standing checks instead of calling _standing_points per area"
        )

    monkeypatch.setattr(hullroutes, "_standing_jobs", _spy_standing_jobs)
    monkeypatch.setattr(hullroutes, "_standing_points", _forbid_single_standing_points)

    got = hullroutes._arrive(grid, links)
    # 1 call for leg starts + 1 single batched call for all off-centre candidates across both blocked areas.
    assert standing_job_calls == [1, 1]

    # Exact parity against `_arrive_jobs` (which runs per-link independent evaluation).
    monkeypatch.setattr(hullroutes, "_standing_jobs", orig_standing_jobs)
    ref = hullroutes._arrive_jobs([grid] * len(links), links)
    np.testing.assert_array_equal(got, ref)


def test_corpus_source_computes_openings_once_with_exact_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures = Path(__file__).parents[1] / "fixtures"
    bsp = fixtures / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    calls = 0
    original = hullfield.opening_cells_with_parts

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    hullroutes._OPENINGS_CACHE.clear()
    monkeypatch.setattr(hullfield, "opening_cells_with_parts", counted)
    monkeypatch.setattr(regions, "sim_cache_dir", lambda: tmp_path)

    sim, mesh = regions._corpus_source(fixtures, "fixture_checkpoint")
    assert calls == 1
    assert mesh.openings is not None

    # A cold recomputation must match the cached Openings bit-for-bit.
    hullroutes._OPENINGS_CACHE.clear()
    fresh = hullroutes.with_openings(sim, sim.collision_mesh(fixtures, player_clip=True), bsp, None)
    assert calls == 2
    assert fresh.openings is not None
    assert np.array_equal(mesh.openings.keys, fresh.openings.keys)
    assert np.array_equal(mesh.openings.low, fresh.openings.low)
    assert np.array_equal(mesh.openings.high, fresh.openings.high)
    assert np.array_equal(mesh.openings.mask, fresh.openings.mask)
    assert np.array_equal(mesh.openings.clip, fresh.openings.clip)


def test_with_openings_cache_misses_when_extent_differs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixtures = Path(__file__).parents[1] / "fixtures"
    bsp = fixtures / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    calls = 0
    original = hullfield.opening_cells_with_parts

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    hullroutes._OPENINGS_CACHE.clear()
    monkeypatch.setattr(hullfield, "opening_cells_with_parts", counted)
    monkeypatch.setattr(regions, "sim_cache_dir", lambda: tmp_path)

    sim, _ = regions._corpus_source(fixtures, "fixture_checkpoint")
    assert calls == 1

    # Expanding map_extent via a climb area outside the original box must miss the cache and recompute.
    base = sim.areas[0]
    shifted_corners = tuple((x + 512.0, y, z) for x, y, z in base.corners)
    extra = replace(
        base,
        id=max(a.id for a in sim.areas) + 1,
        center=(base.center[0] + 512.0, base.center[1], base.center[2]),
        corners=(shifted_corners[0], shifted_corners[1], shifted_corners[2], shifted_corners[3]),
    )
    expanded = replace(sim, climb_areas=(*sim.climb_areas, extra))
    hullroutes.with_openings(expanded, sim.collision_mesh(fixtures, player_clip=True), bsp, None)
    assert calls == 2


def _without_doors_reference(sim: SimMap, mesh: CollisionMesh, *, breakables: bool = False) -> CollisionMesh:
    """Original brute-force reference for ``without_doors``."""
    boxes = [(d.mins, d.maxs) for d in sim.doors if (breakables and d.kind != "door") or hullroutes.player_can_open(d)]
    corners = mesh.vertices[mesh.faces]
    inside = np.zeros(len(mesh.faces), np.bool_)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for low, high in boxes:
        a, b = np.array(low), np.array(high)
        within = ((corners >= a - hullroutes._DOOR_BOX_SLACK) & (corners <= b + hullroutes._DOOR_BOX_SLACK)).all(
            axis=(1, 2)
        )
        on_low = (np.abs(corners - a) <= hullroutes._DOOR_BOX_SLACK).all(axis=1) & (normals > 0)
        on_high = (np.abs(corners - b) <= hullroutes._DOOR_BOX_SLACK).all(axis=1) & (normals < 0)
        flat = np.abs(normals) > 0.99 * np.linalg.norm(normals, axis=1, keepdims=True)
        inside |= within & ~((on_low | on_high) & flat).any(axis=1)
    return hullroutes.with_faces(mesh, ~inside)


@pytest.mark.parametrize("breakables", [False, True])
def test_without_doors_matches_bruteforce_reference(breakables: bool) -> None:
    """AABB-prefiltered ``without_doors`` matches the brute-force reference bit-for-bit."""
    open_door = SimDoor(
        entity=1,
        kind="door",
        mins=(100.0, 200.0, 0.0),
        maxs=(148.0, 208.0, 96.0),
        opening_mode="use",
        locked=False,
        closed=True,
        crossings=(),
    )
    locked_door = SimDoor(
        entity=2,
        kind="door",
        mins=(300.0, 200.0, 0.0),
        maxs=(348.0, 208.0, 96.0),
        opening_mode="use",
        locked=True,
        closed=True,
        crossings=(),
    )
    breakable = SimDoor(
        entity=3,
        kind="breakable",
        mins=(600.0, 500.0, 0.0),
        maxs=(648.0, 512.0, 80.0),
        opening_mode="touch",
        locked=False,
        closed=True,
        crossings=(),
    )
    sim = replace(_yard("yard_coop").sim, doors=(open_door, locked_door, breakable))

    # Combine solid boxes inside each door/breakable, distant geometry, geometry inside the
    # union AABB but outside every individual door box, plus inward-facing frame faces on the
    # low/high boundary planes and a tilted face on the boundary.
    boxes = [
        _box_mesh([(104.0, 201.0, 4.0, 144.0, 207.0, 90.0)]),  # wholly inside open_door
        _box_mesh([(304.0, 201.0, 4.0, 344.0, 207.0, 90.0)]),  # wholly inside locked_door
        _box_mesh([(604.0, 501.0, 4.0, 644.0, 511.0, 76.0)]),  # wholly inside breakable
        _box_mesh([(350.0, 350.0, 10.0, 380.0, 380.0, 60.0)]),  # inside union AABB, outside all boxes
        _box_mesh([(-500.0, -500.0, 0.0, -400.0, -400.0, 64.0)]),  # outside union AABB
    ]
    verts_list = [b.vertices for b in boxes]
    faces_list = []
    v_off = 0
    for b in boxes:
        faces_list.append(b.faces + v_off)
        v_off += len(b.vertices)

    # Extra boundary triangles on open_door:
    # 1) Flat face on low X plane (x=100) facing +X (inward frame -> must be kept).
    # 2) Flat face on high X plane (x=148) facing -X (inward frame -> must be kept).
    # 3) Flat face on low X plane (x=100) facing -X (door's own outward face -> must be removed).
    # 4) Tilted face wholly inside open_door -> must be removed.
    extra_v = np.array(
        [
            [100.0, 201.0, 10.0],
            [100.0, 207.0, 10.0],
            [100.0, 207.0, 80.0],
            [148.0, 201.0, 10.0],
            [148.0, 207.0, 80.0],
            [148.0, 207.0, 10.0],
            [100.0, 201.0, 10.0],
            [100.0, 207.0, 80.0],
            [100.0, 207.0, 10.0],
            [100.0, 201.0, 10.0],
            [120.0, 207.0, 50.0],
            [100.0, 207.0, 80.0],
        ],
        dtype=np.float64,
    )
    extra_f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int64) + v_off
    verts = np.vstack([*verts_list, extra_v])
    faces = np.vstack([*faces_list, extra_f])
    n_faces = len(faces)
    mesh = CollisionMesh(
        vertices=verts,
        faces=faces,
        prop_faces=np.arange(n_faces) % 3 == 0,
        clip_faces=np.zeros(n_faces, np.bool_),
        sheet_faces=np.zeros(n_faces, np.bool_),
        no_floor_faces=np.zeros(n_faces, np.bool_),
        glass_faces=np.zeros(n_faces, np.bool_),
        grate_faces=np.zeros(n_faces, np.bool_),
        pane_faces=np.zeros(n_faces, np.bool_),
        face_materials=np.zeros(n_faces, dtype=np.uint8),
    )

    got = hullroutes.without_doors(sim, mesh, breakables=breakables)
    ref = _without_doors_reference(sim, mesh, breakables=breakables)
    assert np.array_equal(got.faces, ref.faces)
    assert np.array_equal(got.prop_faces, ref.prop_faces)
    assert np.array_equal(got.face_materials, ref.face_materials)
    assert len(got.faces) < len(mesh.faces)

    # Empty doors and empty mesh edge cases.
    no_doors_sim = replace(sim, doors=())
    got_empty_doors = hullroutes.without_doors(no_doors_sim, mesh, breakables=breakables)
    assert np.array_equal(got_empty_doors.faces, mesh.faces)
    empty_mesh = hullroutes.with_faces(mesh, np.zeros(n_faces, np.bool_))
    got_empty_mesh = hullroutes.without_doors(sim, empty_mesh, breakables=breakables)
    assert len(got_empty_mesh.faces) == 0


def test_flat_jobs_per_link_moves_and_gpu_ladders_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flat-indexed `_walk_jobs` and `mover_passes_jobs` with GPU power-of-4 ladders and per-link `moves`
    match 3D reference results bit-for-bit across mixed stride/tick buckets."""
    assert hullroutes._batch_links(10, 16, on_gpu=True) == 256
    assert hullroutes._batch_links(300, 16, on_gpu=True) == 1024
    assert hullroutes._batch_links(1500, 16, on_gpu=True) == 4096
    assert hullroutes._batch_links(10, 16, on_gpu=False) == 16
    assert hullroutes._step_bucket(16, on_gpu=True) == 64
    assert hullroutes._step_bucket(64, on_gpu=True) == 64
    assert hullroutes._step_bucket(128, on_gpu=True) == 256
    assert hullroutes._step_bucket(16, on_gpu=False) == 16

    # Build two small fields packed into one flat buffer: one open floor, one with a blocking wall.
    open_mesh = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0)])
    wall_mesh = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (50.0, -100.0, 0.0, 70.0, 100.0, 120.0)])
    box = np.array([-160.0, -160.0, 320.0, 160.0], dtype=np.float64)
    f0 = hullfield.fields_from_hits([hullfield.field_hits(hullfield.mesh_triangles(open_mesh), box, (-32.0, 160.0))])[0]
    f1 = hullfield.fields_from_hits([hullfield.field_hits(hullfield.mesh_triangles(wall_mesh), box, (-32.0, 160.0))])[0]
    nx0, ny0 = f0.floors.shape[:2]
    nx1, ny1 = f1.floors.shape[:2]
    flat_floors = jnp.asarray(
        np.concatenate([f0.floors.reshape(-1, hullfield.LAYERS), f1.floors.reshape(-1, hullfield.LAYERS)])
    )
    flat_free = jnp.asarray(
        np.concatenate([f0.free.reshape(-1, hullfield.LAYERS), f1.free.reshape(-1, hullfield.LAYERS)])
    )
    g0_flat = (flat_floors, flat_free, f0.origin, 0, nx0, ny0)
    g1_flat = (flat_floors, flat_free, f1.origin, nx0 * ny0, nx1, ny1)
    g0_3d = (f0.floors, f0.free, f0.origin)
    g1_3d = (f1.floors, f1.free, f1.origin)

    s_short = np.array([[0.0, 0.0, 0.0]], np.float32)
    e_short = np.array([[24.0, 0.0, 0.0]], np.float32)
    s_long = np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 0.0]], np.float32)
    e_long = np.array([[180.0, 0.0, 0.0], [160.0, 20.0, 0.0]], np.float32)

    walk_ref = hullroutes._walk_jobs(
        [(g0_3d, s_short, e_short, 16), (g0_3d, s_long, e_long, 128), (g1_3d, s_long, e_long, 64)]
    )
    mover_ref = hullroutes.mover_passes_jobs(
        [(g0_3d, s_short, e_short, 16.0), (g0_3d, s_long, e_long, 16.0), (g1_3d, s_long, e_long, 16.0)],
        step=20.0,
        least=16,
    )
    stand_ref = hullroutes._standing_jobs([(g0_3d, s_long), (g1_3d, np.array([[60.0, 0.0, 0.0]], np.float32))])

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    walk_flat = hullroutes._walk_jobs(
        [(g0_flat, s_short, e_short, 16), (g0_flat, s_long, e_long, 128), (g1_flat, s_long, e_long, 64)]
    )
    mover_flat = hullroutes.mover_passes_jobs(
        [(g0_flat, s_short, e_short, 16.0), (g0_flat, s_long, e_long, 16.0), (g1_flat, s_long, e_long, 16.0)],
        step=20.0,
        least=16,
    )
    stand_flat = hullroutes._standing_jobs([(g0_flat, s_long), (g1_flat, np.array([[60.0, 0.0, 0.0]], np.float32))])

    for a, b in zip(walk_flat, walk_ref, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(mover_flat, mover_ref, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(stand_flat, stand_ref, strict=True):
        np.testing.assert_array_equal(a, b)


def test_walk_tiles_portals_before_shifts_skips_resolved_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_walk_tiles` tries portals on the already-built tile grid before building shifted grids, skipping
    shifted-grid rasterization for groups fully resolved via portals and calling `_standing_jobs` once."""
    # Two adjacent rooms with a pillar right on the centre-to-centre line (x=100, y=0) so straight walk fails,
    # while the shared border at y=+/-48 is wide open so `_walk_portals` passes on the tile grid.
    a0 = SimArea(
        0, (0.0, 0.0, 0.0), 0, ((-60.0, -80.0, 0.0), (100.0, -80.0, 0.0), (100.0, 80.0, 0.0), (-60.0, 80.0, 0.0)), None
    )
    a1 = SimArea(
        1,
        (200.0, 0.0, 0.0),
        0,
        ((100.0, -80.0, 0.0), (260.0, -80.0, 0.0), (260.0, 80.0, 0.0), (100.0, 80.0, 0.0)),
        None,
    )
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (92.0, -14.0, 0.0, 108.0, 14.0, 120.0)])
    sim = SimMap(
        "pillar_coop",
        2,
        (a0, a1),
        (SimEdge(0, 1, 200.0, 1.0, "walk"), SimEdge(1, 0, 200.0, 1.0, "walk")),
        visibility_matrix([0, 1], {0: [0, 1], 1: [0, 1]}),
        (),
    )
    shift_calls: list[int] = []
    orig_grids = hullroutes._grids_for_requests

    def _spy_grids(triangles: hullfield.MeshTriangles, requests: Any, cell: float = hullfield.CELL) -> Any:
        shift_calls.append(len(requests))
        return orig_grids(triangles, requests, cell)

    monkeypatch.setattr(hullroutes, "_grids_for_requests", _spy_grids)
    assert blocked_links(sim, mesh, exact=False) == frozenset()
    # Both links passed via `_walk_portals` on the initial tile grid, so ZERO shifted grids were built.
    assert shift_calls == []


def test_walked_on_map_uses_aligned_sub_boxes_with_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_walked_on_map` builds grid-phase-aligned tight sub-boxes instead of rasterizing the whole map when
    the sub-boxes are smaller, and matches `_arrive(_whole_map_field(...))` bit-for-bit."""
    # Spread three areas across a large 2400x2400 map so two nearby areas' sub-box is far smaller than map_extent.
    a0 = SimArea(
        0, (0.0, 0.0, 0.0), 0, ((-48.0, -48.0, 0.0), (48.0, -48.0, 0.0), (48.0, 48.0, 0.0), (-48.0, 48.0, 0.0)), None
    )
    a1 = SimArea(
        1, (112.0, 0.0, 0.0), 0, ((64.0, -48.0, 0.0), (160.0, -48.0, 0.0), (160.0, 48.0, 0.0), (64.0, 48.0, 0.0)), None
    )
    a2 = SimArea(
        2,
        (2400.0, 2400.0, 0.0),
        0,
        ((2352.0, 2352.0, 0.0), (2448.0, 2352.0, 0.0), (2448.0, 2448.0, 0.0), (2352.0, 2448.0, 0.0)),
        None,
    )
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 2600.0, 2600.0, 0.0)])
    sim = SimMap(
        "wide_coop",
        2,
        (a0, a1, a2),
        (SimEdge(0, 1, 112.0, 1.0, "walk"), SimEdge(1, 0, 112.0, 1.0, "walk")),
        visibility_matrix([0, 1, 2], {0: [0, 1], 1: [0, 1], 2: [2]}),
        (),
    )
    triangles = hullfield.mesh_triangles(mesh)
    links = frozenset({(0, 1), (1, 0)})

    def _forbid_whole_map(*_: object, **__: object) -> object:
        raise AssertionError("_walked_on_map must use aligned sub-boxes instead of rasterizing the whole map")

    with monkeypatch.context() as patch:
        patch.setattr(hullroutes, "_whole_map_field", _forbid_whole_map)
        got = hullroutes._walked_on_map(triangles, sim, links)

    # Exact parity against the full whole-map field.
    whole_grid = hullroutes._whole_map_field(triangles, sim)
    areas = {a.id: a for a in sim.areas}
    pairs = sorted(links)
    ref_good = hullroutes._arrive(whole_grid, [(areas[a], areas[b]) for a, b in pairs])
    ref = frozenset(p for p, ok in zip(pairs, ref_good, strict=True) if ok)
    assert got == ref
    assert got == links


def test_grids_for_requests_deduplicates_exact_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_grids_for_requests` rasterizes identical `(box, z_span)` requests only once."""
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 200.0, 200.0, 0.0)])
    triangles = hullfield.mesh_triangles(mesh)
    box = np.array([-64.0, -64.0, 64.0, 64.0], dtype=np.float64)
    seen_counts: list[int] = []
    orig_hits = hullfield.field_hits_many

    def _spy_hits(tris: hullfield.MeshTriangles, reqs: Any, *args: Any, **kwargs: Any) -> Any:
        seen_counts.append(len(reqs))
        return orig_hits(tris, reqs, *args, **kwargs)

    monkeypatch.setattr(hullfield, "field_hits_many", _spy_hits)
    grids = hullroutes._grids_for_requests(triangles, [(box, (-32.0, 160.0))] * 4)
    assert seen_counts == [1]
    assert len(grids) == 4
    assert grids[0] is grids[1] is grids[2] is grids[3]


def test_corpus_source_symlink_and_default_models_computes_openings_and_mesh_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_corpus_source` computes openings once and builds the collision mesh once even when the map folder is a
    symlink and `default_corpus_dir()` has a `models/` directory that the corpus itself does not."""
    from mapgen.geometry import collision  # noqa: PLC0415
    from mapgen.sim import map as sim_map_mod  # noqa: PLC0415

    fixtures = Path(__file__).parents[1] / "fixtures"
    symlink_corpus = tmp_path / "corpus"
    symlink_corpus.mkdir()
    (symlink_corpus / "fixture_checkpoint").symlink_to(fixtures / "fixture_checkpoint")

    # Give `default_corpus_dir()` a `models/` folder while `symlink_corpus` has none: previously
    # `build_sim_map` fell back to `default_corpus_dir()` while `_corpus_source` resolved `None`.
    fallback_corpus = tmp_path / "default_corpus"
    (fallback_corpus / "models").mkdir(parents=True)

    openings_calls = 0
    orig_openings = hullfield.opening_cells_with_parts

    def counted_openings(*args: Any, **kwargs: Any) -> Any:
        nonlocal openings_calls
        openings_calls += 1
        return orig_openings(*args, **kwargs)

    mesh_builds: list[bool] = []
    orig_build_mesh = collision._build_collision_mesh

    def counted_build_mesh(*args: Any, **kwargs: Any) -> Any:
        mesh_builds.append(bool(kwargs.get("player_clip", False)))
        return orig_build_mesh(*args, **kwargs)

    hullroutes._OPENINGS_CACHE.clear()
    collision._COLLISION_MESH_CACHE.clear()
    monkeypatch.setattr(hullfield, "opening_cells_with_parts", counted_openings)
    monkeypatch.setattr(collision, "_build_collision_mesh", counted_build_mesh)
    monkeypatch.setattr(sim_map_mod, "default_corpus_dir", lambda: fallback_corpus)
    monkeypatch.setattr(regions, "sim_cache_dir", lambda: tmp_path / "sim_cache")

    sim, mesh = regions._corpus_source(symlink_corpus, "fixture_checkpoint")
    assert openings_calls == 1
    assert mesh_builds == [True]
    assert mesh.openings is not None
    assert sim.ray_visibility is not None

    # Ray visibility built with `player_clip=True` must match `player_clip=False` bit-for-bit.
    bsp = symlink_corpus / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    sight_only_mesh = collision.load_collision_mesh(bsp, player_clip=False)
    ref_vis = sim.with_ray_visibility(sight_only_mesh).ray_visibility
    assert ref_vis is not None
    assert np.array_equal(sim.ray_visibility, ref_vis)

    # Cold recomputation of openings must match bit-for-bit.
    hullroutes._OPENINGS_CACHE.clear()
    fresh = hullroutes.with_openings(sim, sim.collision_mesh(symlink_corpus, player_clip=True), bsp, None)
    assert openings_calls == 2
    assert fresh.openings is not None
    assert np.array_equal(mesh.openings.keys, fresh.openings.keys)
    assert np.array_equal(mesh.openings.low, fresh.openings.low)
    assert np.array_equal(mesh.openings.high, fresh.openings.high)
    assert np.array_equal(mesh.openings.mask, fresh.openings.mask)
    assert np.array_equal(mesh.openings.clip, fresh.openings.clip)


def test_load_collision_mesh_cache_isolates_copies_and_bounds_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`load_collision_mesh` reuses geometry via shallow copies without leaking caller attributes and stays bounded."""
    import shutil  # noqa: PLC0415

    from mapgen.geometry import collision  # noqa: PLC0415

    fixtures = Path(__file__).parents[1] / "fixtures"
    bsp_a = fixtures / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    bsp_b = tmp_path / "fixture_checkpoint_copy.bsp"
    shutil.copy2(bsp_a, bsp_b)

    builds = 0
    orig_build = collision._build_collision_mesh

    def counted_build(*args: Any, **kwargs: Any) -> Any:
        nonlocal builds
        builds += 1
        return orig_build(*args, **kwargs)

    collision._COLLISION_MESH_CACHE.clear()
    monkeypatch.setattr(collision, "_build_collision_mesh", counted_build)

    first = collision.load_collision_mesh(bsp_a, player_clip=True)
    first.walked = np.zeros((0, 4, 3), dtype=np.float64)
    second = collision.load_collision_mesh(bsp_a, player_clip=True)
    assert builds == 1
    assert first is not second
    assert second.walked is None
    assert first.faces is second.faces

    # Loading two more distinct entries must evict the oldest to keep the cache bounded.
    collision.load_collision_mesh(bsp_a, player_clip=False)
    collision.load_collision_mesh(bsp_b, player_clip=True)
    assert builds == 3
    assert len(collision._COLLISION_MESH_CACHE) == collision._COLLISION_MESH_CACHE_MAX


def test_walk_portals_flat_fused_matches_3d_reference_with_single_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fused flat `_walk_portals` matches 3D reference bit-for-bit across open, pillar, wall, and blocked-centre
    links while performing a single `jax.device_get` sync."""
    a0 = SimArea(
        0, (0.0, 0.0, 0.0), 0, ((-60.0, -80.0, 0.0), (100.0, -80.0, 0.0), (100.0, 80.0, 0.0), (-60.0, 80.0, 0.0)), None
    )
    a1 = SimArea(
        1,
        (200.0, 0.0, 0.0),
        0,
        ((100.0, -80.0, 0.0), (260.0, -80.0, 0.0), (260.0, 80.0, 0.0), (100.0, 80.0, 0.0)),
        None,
    )
    # 1) Pillar on centre-to-centre line: straight fails, portal fractions 0.2/0.8 pass.
    m_pillar = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (92.0, -14.0, 0.0, 108.0, 14.0, 120.0)])
    # 2) Full wall along shared border: all portal fractions fail.
    m_wall = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (92.0, -120.0, 0.0, 108.0, 120.0, 120.0)])
    # 3) Post covering near centre (0, 0) while shared border is open: `~stood` lets link walk from border.
    m_post = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (-12.0, -12.0, 0.0, 12.0, 12.0, 120.0)])

    box = np.array([-160.0, -160.0, 320.0, 160.0], dtype=np.float64)
    fields = [
        hullfield.fields_from_hits([hullfield.field_hits(hullfield.mesh_triangles(m), box, (-32.0, 160.0))])[0]
        for m in (m_pillar, m_wall, m_post)
    ]
    grids_3d = [(f.floors, f.free, f.origin) for f in fields]
    flat_fl = jnp.asarray(np.concatenate([f.floors.reshape(-1, hullfield.LAYERS) for f in fields]))
    flat_fr = jnp.asarray(np.concatenate([f.free.reshape(-1, hullfield.LAYERS) for f in fields]))
    grids_flat: list[tuple[Any, ...]] = []
    off = 0
    for f in fields:
        nx, ny = f.floors.shape[:2]
        grids_flat.append((flat_fl, flat_fr, f.origin, off, nx, ny))
        off += nx * ny

    starts = np.array([a0.center, a1.center, a0.center, a0.center], np.float32)
    ends = np.array([a1.center, a0.center, a1.center, a1.center], np.float32)
    sources = [a0, a1, a0, a0]
    targets = [a1, a0, a1, a1]
    strides = (64, 128, 64)
    members_list = [[0, 1], [2], [3]]

    tiles_3d = [hullroutes._Tile(m, s, 64.0, g) for m, s, g in zip(members_list, strides, grids_3d, strict=True)]
    passes_3d = np.zeros(4, np.bool_)
    hullroutes._walk_portals(
        tiles_3d,
        [list(m) for m in members_list],
        starts=starts,
        ends=ends,
        sources=sources,
        targets=targets,
        passes=passes_3d,
    )

    device_get_calls = 0
    orig_device_get = jax.device_get

    def _spy_device_get(x: Any) -> Any:
        nonlocal device_get_calls
        device_get_calls += 1
        return orig_device_get(x)

    tiles_flat = [hullroutes._Tile(m, s, 64.0, g) for m, s, g in zip(members_list, strides, grids_flat, strict=True)]
    passes_flat = np.zeros(4, np.bool_)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "device_get", _spy_device_get)
    hullroutes._walk_portals(
        tiles_flat,
        [list(m) for m in members_list],
        starts=starts,
        ends=ends,
        sources=sources,
        targets=targets,
        passes=passes_flat,
    )

    assert device_get_calls == 1
    np.testing.assert_array_equal(passes_flat, passes_3d)
    assert passes_flat.tolist() == [True, True, False, True]


def test_arrive_jobs_flat_fused_matches_3d_reference_with_single_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fused flat `_arrive_jobs` matches 3D reference bit-for-bit across open, blocked-near-centre,
    blocked-far-centre, completely-blocked, and walled links with a single `jax.device_get` sync."""
    mesh = _box_mesh(
        [
            (-256.0, -256.0, -16.0, 512.0, 320.0, 0.0),
            (-10.0, -10.0, 0.0, 10.0, 10.0, 128.0),  # blocks centre of a_near_blocked (0, 0)
            (118.0, -10.0, 0.0, 138.0, 10.0, 128.0),  # blocks centre of a_far_blocked (128, 0)
            (200.0, -70.0, 0.0, 340.0, 70.0, 128.0),  # completely fills a_filled (256, 0)
            (54.0, 120.0, 0.0, 74.0, 260.0, 128.0),  # wall between a_wall_l (0, 192) and a_wall_r (128, 192)
        ]
    )
    box = np.array([-160.0, -160.0, 420.0, 280.0], dtype=np.float64)
    field = hullfield.fields_from_hits([hullfield.field_hits(hullfield.mesh_triangles(mesh), box, (-32.0, 160.0))])[0]
    grid_3d = (field.floors, field.free, field.origin)
    nx, ny = field.floors.shape[:2]
    grid_flat = (
        jnp.asarray(field.floors.reshape(-1, hullfield.LAYERS)),
        jnp.asarray(field.free.reshape(-1, hullfield.LAYERS)),
        field.origin,
        0,
        nx,
        ny,
    )

    def _rect(aid: int, cx: float, cy: float) -> SimArea:
        return SimArea(
            id=aid,
            center=(cx, cy, 0.0),
            corners=(
                (cx - 56.0, cy - 56.0, 0.0),
                (cx + 56.0, cy - 56.0, 0.0),
                (cx + 56.0, cy + 56.0, 0.0),
                (cx - 56.0, cy + 56.0, 0.0),
            ),
            attributes=0,
            place="",
            hiding_spots=(),
        )

    a_near_blocked = _rect(1, 0.125, -0.125)
    a_far_blocked = _rect(2, 128.125, 0.125)
    a_open = _rect(3, 64.0, 96.0)
    a_filled = _rect(4, 256.0, 0.0)
    a_wall_l = _rect(5, 0.0, 192.0)
    a_wall_r = _rect(6, 128.0, 192.0)

    links = [
        (a_open, a_far_blocked),
        (a_near_blocked, a_open),
        (a_near_blocked, a_far_blocked),
        (a_filled, a_open),
        (a_wall_l, a_wall_r),
    ]
    ref = hullroutes._arrive_jobs([grid_3d] * len(links), links)

    device_get_calls = 0
    orig_device_get = jax.device_get

    def _spy_device_get(x: Any) -> Any:
        nonlocal device_get_calls
        device_get_calls += 1
        return orig_device_get(x)

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "device_get", _spy_device_get)
    got = hullroutes._arrive_jobs([grid_flat] * len(links), links)

    assert device_get_calls == 1
    np.testing.assert_array_equal(got, ref)
    assert not got[3]
    assert not got[4]


def test_mover_passes_jobs_require_standing_flat_matches_3d(monkeypatch: pytest.MonkeyPatch) -> None:
    """`mover_passes_jobs(..., require_standing=True)` fuses start standing into `_mover_walk_stacked_flat`."""
    mesh = _box_mesh([(-200.0, -200.0, -20.0, 400.0, 200.0, 0.0), (-12.0, -12.0, 0.0, 12.0, 12.0, 120.0)])
    box = np.array([-160.0, -160.0, 320.0, 160.0], dtype=np.float64)
    field = hullfield.fields_from_hits([hullfield.field_hits(hullfield.mesh_triangles(mesh), box, (-32.0, 160.0))])[0]
    nx, ny = field.floors.shape[:2]
    grid_3d = (field.floors, field.free, field.origin)
    grid_flat = (
        jnp.asarray(field.floors.reshape(-1, hullfield.LAYERS)),
        jnp.asarray(field.free.reshape(-1, hullfield.LAYERS)),
        field.origin,
        0,
        nx,
        ny,
    )
    starts = np.array([[0.0, 0.0, 0.0], [64.0, 0.0, 0.0]], np.float32)
    ends = np.array([[128.0, 0.0, 0.0], [160.0, 0.0, 0.0]], np.float32)
    ref = hullroutes.mover_passes_jobs([(grid_3d, starts, ends, 16.0)], step=20.0, require_standing=True)[0]

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    got = hullroutes.mover_passes_jobs([(grid_flat, starts, ends, 16.0)], step=20.0, require_standing=True)[0]
    np.testing.assert_array_equal(got, ref)
    assert got.tolist() == [False, True]
