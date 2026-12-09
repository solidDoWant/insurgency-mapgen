"""Nav heights are moved onto the collision mesh floor, and areas with no floor near them are cut off."""

from __future__ import annotations

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.ground import SNAP_LIMIT, SNAP_TOLERANCE, snap_to_ground
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix

FLOOR = 100.0


def _floor() -> CollisionMesh:
    vertices = [(-500, -500, FLOOR), (500, -500, FLOOR), (500, 500, FLOOR), (-500, 500, FLOOR)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def _area(area_id: int, x: float, z: float) -> SimArea:
    corners = ((x - 10, -10, z), (x + 10, -10, z), (x + 10, 10, z), (x - 10, 10, z))
    return SimArea(area_id, (x, 0.0, z), 0, corners, None)


def _map(*heights: float) -> SimMap:
    areas = tuple(_area(i + 1, 40.0 * i, z) for i, z in enumerate(heights))
    edges = tuple(SimEdge(a.id, b.id, 40.0, 1.0, "walk") for a in areas for b in areas if abs(a.id - b.id) == 1)
    ids = [a.id for a in areas]
    return SimMap("t", None, areas, edges, visibility_matrix(ids, {}), ())


def test_area_above_the_floor_is_moved_down_onto_it() -> None:
    sim, report = snap_to_ground(_map(FLOOR + 90.0), _floor())
    area = sim.areas[0]
    assert area.center[2] == FLOOR
    assert [c[2] for c in area.corners] == [FLOOR] * 4
    assert report.moved == (1,)
    assert report.floating == ()


def test_area_on_the_floor_keeps_its_height() -> None:
    sim, report = snap_to_ground(_map(FLOOR + SNAP_TOLERANCE), _floor())
    assert sim.areas[0].center[2] == FLOOR + SNAP_TOLERANCE
    assert report.moved == ()


def test_area_just_past_the_tolerance_is_moved() -> None:
    sim, _ = snap_to_ground(_map(FLOOR + SNAP_TOLERANCE + 0.5), _floor())
    assert sim.areas[0].center[2] == FLOOR


def test_area_at_the_snap_limit_is_moved_and_one_past_it_is_cut_off() -> None:
    sim, report = snap_to_ground(_map(FLOOR + SNAP_LIMIT, FLOOR + SNAP_LIMIT + 1.0), _floor())
    assert sim.areas[0].center[2] == FLOOR
    assert report.floating == (2,)
    assert sim.areas[1].center[2] == FLOOR + SNAP_LIMIT + 1.0
    assert sim.edges == ()


def test_edges_between_kept_areas_survive_a_cut_off_neighbour() -> None:
    sim, report = snap_to_ground(_map(FLOOR, FLOOR + 1.0, FLOOR + 400.0), _floor())
    assert report.floating == (3,)
    assert sorted((e.source, e.target) for e in sim.edges) == [(1, 2), (2, 1)]


def test_snapping_twice_gives_the_same_map() -> None:
    once, _ = snap_to_ground(_map(FLOOR + 60.0, FLOOR + 3.0), _floor())
    twice, report = snap_to_ground(once, _floor())
    assert twice.areas == once.areas
    assert report.moved == ()


def test_area_on_player_clip_stays_on_it() -> None:
    # Player clip 30 above the floor: an area on it is not moved down to the floor.
    floor = _floor()
    clip_top = FLOOR + 30.0
    clip = [(-500, -500, clip_top), (500, -500, clip_top), (500, 500, clip_top), (-500, 500, clip_top)]
    vertices = [*floor.vertices.tolist(), *clip]
    faces = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
    mesh = CollisionMesh(vertices, faces, clip_faces=[False, False, True, True])
    sim, report = snap_to_ground(_map(clip_top), mesh)
    assert sim.areas[0].center[2] == clip_top
    assert report.moved == ()
