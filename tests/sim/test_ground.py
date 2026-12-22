"""Nav heights are moved onto the collision mesh floor, and areas with no floor near them are cut off."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.ground import HEADROOM, SNAP_LIMIT, SNAP_TOLERANCE, snap_to_ground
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


def _slabs(*slabs: tuple[float, float, float, float, float]) -> CollisionMesh:
    """Flat rectangles (x from, x to, y from, y to, z)."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for x0, x1, y0, y1, z in slabs:
        k = len(vertices)
        vertices += [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return CollisionMesh(vertices, faces)


def _stair_map() -> SimMap:
    """A floor (area 1), a stair 100 long that climbs from z 0 to z 60 (area 2), and the landing (area 3)."""

    def area(area_id: int, x0: float, x1: float, z0: float, z1: float) -> SimArea:
        corners = ((x0, -50.0, z0), (x1, -50.0, z1), (x1, 50.0, z1), (x0, 50.0, z0))
        return SimArea(area_id, ((x0 + x1) / 2, 0.0, (z0 + z1) / 2), 0, corners, None)

    areas = (area(1, -100, 0, 0, 0), area(2, 0, 100, 0, 60), area(3, 100, 200, 60, 60))
    edges = tuple(SimEdge(a, b, 100.0, 1.0, "walk") for a, b in ((1, 2), (2, 1), (2, 3), (3, 2)))
    return SimMap("t", None, areas, edges, visibility_matrix([1, 2, 3], {}), ())


# The steps of the stair of `_stair_map`: each is as high as the nav plane at its middle, with 6 units of air to
# the next one. The gap at x 47 to 53 is under the centre of the area.
_STEPS = ((0, 22, 6), (28, 47, 24), (53, 72, 36), (78, 100, 54))


def _stair_mesh(*below: tuple[float, float, float, float, float]) -> CollisionMesh:
    return _slabs((-100, 0, -50, 50, 0), (100, 200, -50, 50, 60), *((a, b, -50, 50, z) for a, b, z in _STEPS), *below)


def test_a_stair_with_its_centre_over_a_gap_between_two_steps_keeps_its_links() -> None:
    before = _stair_map()
    sim, report = snap_to_ground(before, _stair_mesh())
    assert report.floating == ()
    assert sim.edges == before.edges
    # The steps follow the nav plane, whose height at the centre is 30.
    assert sim.areas[1].center == pytest.approx((50.0, 0.0, 30.0), abs=SNAP_TOLERANCE)


def test_a_centre_over_a_gap_takes_the_height_of_the_steps_not_of_the_ground_under_the_stair() -> None:
    # The ground is 80 units under the centre: near enough for a ray through the gap to call it the floor.
    sim, report = snap_to_ground(_stair_map(), _stair_mesh((-100, 200, -50, 50, -50)))
    assert report.floating == ()
    assert sim.areas[1].center[2] == pytest.approx(30.0, abs=SNAP_TOLERANCE)


def test_a_stair_over_empty_space_loses_its_links() -> None:
    mesh = _slabs((-100, 0, -50, 50, 0), (100, 200, -50, 50, 60))
    sim, report = snap_to_ground(_stair_map(), mesh)
    assert report.floating == (2,)
    assert sim.edges == ()


@pytest.mark.parametrize(("tiles", "floating"), [(8, (1,)), (9, ())])
def test_an_area_floats_when_fewer_than_a_third_of_its_25_points_have_a_floor(
    tiles: int, floating: tuple[int, ...]
) -> None:
    # The area is 20 x 20 around (0, 0), so its points are 4 apart from -8 to 8. The tiles start at a corner, so
    # none is under the centre.
    spots = [(x, y) for y in (-8, -4, 0, 4, 8) for x in (-8, -4, 0, 4, 8) if (x, y) != (0, 0)][:tiles]
    mesh = _slabs(*((x - 1, x + 1, y - 1, y + 1, FLOOR) for x, y in spots))
    _, report = snap_to_ground(_map(FLOOR), mesh)
    assert report.floating == floating


def test_a_centre_on_the_edge_of_a_ledge_stays_on_the_ledge() -> None:
    # The ledge is under 10 of the 25 points and the centre; the drop beside it is 100 deep.
    sim, report = snap_to_ground(_map(FLOOR), _slabs((-50, 50, -50, 1, FLOOR), (-50, 50, 1, 50, FLOOR - 100)))
    assert sim.areas[0].center[2] == FLOOR
    assert report.floating == ()


def test_a_centre_beside_a_narrow_ledge_takes_the_height_of_the_ledge() -> None:
    # Two strips at the nav's height are under 10 of the 25 points; the centre is over the drop between them.
    strips = _slabs((-50, 50, -50, -7, FLOOR), (-50, 50, 7, 50, FLOOR), (-50, 50, -50, 50, FLOOR - 100))
    sim, report = snap_to_ground(_map(FLOOR), strips)
    assert sim.areas[0].center[2] == FLOOR
    assert report.floating == ()


@pytest.mark.parametrize(("depth", "floating"), [(HEADROOM, ()), (HEADROOM + 1, (1,))])
def test_a_floor_far_under_a_hole_does_not_hold_an_area_whose_centre_has_none(
    depth: float, floating: tuple[int, ...]
) -> None:
    mesh = _slabs((-50, 50, -50, -3, FLOOR - depth), (-50, 50, 3, 50, FLOOR - depth))
    _, report = snap_to_ground(_map(FLOOR), mesh)
    assert report.floating == floating


def test_hiding_spots_stand_on_the_floor_and_one_over_a_hole_moves_with_its_area() -> None:
    before = _map(FLOOR + 30)
    spots = ((10.0, 10.0, FLOOR + 30), (45.0, 45.0, FLOOR + 30))
    before = replace(before, areas=(replace(before.areas[0], hiding_spots=spots),))
    # The floor ends at x 40, so the second spot has nothing under it.
    sim, _ = snap_to_ground(before, _slabs((-50, 40, -50, 50, FLOOR)))
    assert sim.areas[0].hiding_spots == ((10.0, 10.0, FLOOR), (45.0, 45.0, FLOOR))
