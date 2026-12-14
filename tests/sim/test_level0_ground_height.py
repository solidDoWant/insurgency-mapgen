"""A bot's height follows the ground under it, not a straight line to its goal."""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullroutes
from mapgen.sim.hullfield import HullField, build_field, pack_fields
from mapgen.sim.hullroutes import _standing, mover_passes, passable_links
from mapgen.sim.level0env import REACH_RADIUS, Level0Config, grounded, on_ground, route_whole, waypoint_reached
from mapgen.sim.level0tables import route_links
from mapgen.sim.regions import LINK_SAMPLES


def _ground(
    centers: list[list[float]],
    links: list[list[int]],
    half_width: float = 10.0,
    bounds: list[list[float]] | None = None,
    floors: np.ndarray[Any, Any] | None = None,
) -> Any:
    # Without a mesh the floor of each link runs straight from one centre height to the other.
    heights = np.asarray(centers, np.float32)[:, 2]
    ends = np.where(np.asarray(links) >= 0, heights[np.maximum(np.asarray(links), 0)], heights[:, None])
    along = np.linspace(0.0, 1.0, LINK_SAMPLES, dtype=np.float32)
    link_floors = heights[:, None, None] + (ends - heights[:, None])[..., None] * along
    return SimpleNamespace(
        # The tables are shared by the maps: a leading map axis, and the episode's map is the only one.
        map_id=jnp.int32(0),
        link_floors=jnp.asarray(link_floors, jnp.float32)[None],
        bounds=jnp.asarray(bounds if bounds is not None else np.zeros((len(centers), 4)), jnp.float32)[None],
        floors=jnp.asarray(floors if floors is not None else np.zeros((len(centers), 5, 5)), jnp.float32)[None],
        centers=jnp.asarray(centers, jnp.float32)[None],
        area_count=jnp.int32(len(centers)),
        links=jnp.asarray(links, jnp.int32)[None],
        half_width=jnp.float32(half_width),
        climb_link=None,
    )


def _stair() -> Any:
    # Two areas 100 apart, the second 40 higher.
    return _ground([[0, 0, 0], [100, 0, 40]], [[1], [0]])


def test_height_blends_along_a_strip_between_two_centres() -> None:
    out = np.asarray(on_ground(_stair(), jnp.asarray([25.0, 0.0, 300.0])))
    assert out[2] == np.float32(10.0)
    assert np.allclose(out[:2], [25.0, 0.0])


def test_height_at_a_centre_is_the_centre_height() -> None:
    out = np.asarray(on_ground(_stair(), jnp.asarray([100.0, 0.0, -50.0])))
    assert out[2] == np.float32(40.0)


def test_a_point_off_the_ground_is_pulled_onto_it_with_the_floor_height() -> None:
    out = np.asarray(on_ground(_stair(), jnp.asarray([50.0, 30.0, 0.0])))
    assert np.allclose(out, [50.0, 10.0, 20.0])


def test_where_two_floors_overlap_the_bot_keeps_the_one_it_is_on() -> None:
    # A landing at z 0 and one at z 200 over it, each with its own link to a neighbour.
    ground = _ground([[0, 0, 0], [100, 0, 0], [0, 0, 200], [100, 0, 200]], [[1], [0], [3], [2]])
    low = np.asarray(on_ground(ground, jnp.asarray([50.0, 0.0, 5.0])))
    high = np.asarray(on_ground(ground, jnp.asarray([50.0, 0.0, 195.0])))
    assert low[2] == 0.0
    assert high[2] == 200.0


def test_height_over_an_area_comes_from_its_floor_grid() -> None:
    # One 100 x 100 area whose floor rises 4 units per grid step along x, though its centre is level at 0.
    floors = np.tile(np.arange(5, dtype=np.float32) * 4.0, (5, 1)).T[None]
    ground = _ground([[50, 50, 0]], [[-1]], half_width=60.0, bounds=[[0, 0, 100, 100]], floors=floors)
    at_edge = np.asarray(on_ground(ground, jnp.asarray([100.0, 50.0, 0.0])))
    quarter = np.asarray(on_ground(ground, jnp.asarray([25.0, 50.0, 0.0])))
    between = np.asarray(on_ground(ground, jnp.asarray([37.5, 50.0, 0.0])))
    assert at_edge[2] == np.float32(16.0)
    assert quarter[2] == np.float32(4.0)
    assert between[2] == np.float32(6.0)


def test_a_point_off_every_area_rectangle_keeps_the_strip_height() -> None:
    floors = np.full((2, 5, 5), 99.0, np.float32)
    ground = _ground(
        [[0, 0, 0], [100, 0, 40]],
        [[1], [0]],
        bounds=[[-5, -5, 5, 5], [95, -5, 105, 5]],
        floors=floors,
    )
    out = np.asarray(on_ground(ground, jnp.asarray([50.0, 0.0, 0.0])))
    assert out[2] == np.float32(20.0)


def _with_hull(ground: Any, field: HullField, on: bool = True) -> Any:
    heights, corners = pack_fields(field.floors[None], field.free[None], np.asarray(field.origin, np.float32)[None])
    ground.hull_heights = jnp.asarray(heights)
    ground.hull_origin = jnp.asarray(corners[0])
    ground.has_hull = jnp.bool_(on)
    ground.map_id = jnp.int32(0)
    return ground


def _ledge(top: float) -> HullField:
    # Open ground with a block from x 20 whose top is `top` units up.
    mesh = CollisionMesh(*_box_mesh([(-300, -300, -20, 300, 300, 0), (20, -100, 0, 100, 100, top)]))
    return build_field(mesh, np.array([-200.0, -200.0, 200.0, 200.0]), (-100.0, 300.0))


def _box_mesh(boxes: list[tuple[float, ...]]) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[np.ndarray[Any, Any]] = []
    faces: list[list[int]] = []
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for x0, y0, z0, x1, y1, z1 in boxes:
        corners = np.array(list(itertools.product((x0, x1), (y0, y1), (z0, z1))), np.float64)
        middle, base = corners.mean(axis=0), len(vertices) * 8
        for side in sides:
            normal = np.cross(corners[side[1]] - corners[side[0]], corners[side[2]] - corners[side[0]])
            out = side if normal @ (corners[list(side)].mean(axis=0) - middle) >= 0 else side[::-1]
            faces += [[base + out[0], base + out[1], base + out[2]], [base + out[0], base + out[2], base + out[3]]]
        vertices.append(corners)
    return np.concatenate(vertices), np.array(faces, np.int64)


def test_with_a_hull_field_a_bot_stops_at_a_wall_the_nav_ground_lets_it_cross() -> None:
    # The nav strip runs through the block (it is too high to climb); only the hull field knows it is there.
    ground = _ground([[0, 0, 0], [100, 0, 0]], [[1], [0]])
    start, end = jnp.asarray([0.0, 0.0, 0.0]), jnp.asarray([10.0, 0.0, 0.0])
    hull = np.asarray(grounded(_with_hull(ground, _ledge(60.0)), start, end, jnp.bool_(False)))
    nav = np.asarray(grounded(_with_hull(ground, _ledge(60.0), on=False), start, end, jnp.bool_(False)))
    assert hull[0] < 10.0
    assert np.allclose(hull[1:], [0.0, 0.0])
    assert np.allclose(nav, [10.0, 0.0, 0.0])


def test_a_hull_does_not_climb_a_ledge_above_a_stair_step_where_the_nav_ground_rises() -> None:
    # The nav says the next area is 40 up (a jump): the motor cannot jump, so the ledge is a wall.
    ground = _ground([[0, 0, 0], [60, 0, 40]], [[1], [0]], half_width=40.0)
    out = np.asarray(
        grounded(
            _with_hull(ground, _ledge(40.0)),
            jnp.asarray([0.0, 0.0, 0.0]),
            jnp.asarray([30.0, 0.0, 0.0]),
            jnp.bool_(False),
        )
    )
    assert out[0] < 30.0
    assert out[2] == 0.0


def test_a_hull_the_wall_stops_short_of_a_waypoint_still_reaches_it() -> None:
    # The waypoint is 16 units from the wall: the 17-unit half width keeps the hull 5 units short of it.
    ground = _with_hull(_ground([[0, 0, 0], [100, 0, 0]], [[1], [0]]), _ledge(60.0))
    waypoint = jnp.asarray([4.0, 0.0, 0.0])
    stopped, wanted = jnp.asarray([-1.0, 0.0, 0.0]), jnp.asarray([3.0, 0.0, 0.0])
    assert bool(waypoint_reached(ground, stopped, wanted, waypoint))
    assert not bool(waypoint_reached(ground, stopped, stopped, waypoint))
    assert not bool(waypoint_reached(_off(ground), stopped, wanted, waypoint))


def test_a_blocked_hull_does_not_reach_a_waypoint_more_than_a_cell_away() -> None:
    ground = _with_hull(_ground([[0, 0, 0], [100, 0, 0]], [[1], [0]]), _ledge(60.0))
    stopped, wanted = jnp.asarray([-1.0, 0.0, 0.0]), jnp.asarray([3.0, 0.0, 0.0])
    assert bool(waypoint_reached(ground, stopped, wanted, jnp.asarray([7.0, 0.0, 0.0])))
    assert not bool(waypoint_reached(ground, stopped, wanted, jnp.asarray([7.5, 0.0, 0.0])))


def _off(ground: Any) -> Any:
    ground.has_hull = jnp.bool_(False)
    return ground


def test_a_route_that_stops_at_an_area_is_not_whole() -> None:
    # The second route stays at its second point: the walk found no link out there. Either the bot's route
    # or the target's may be the one that stops.
    route = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        ]
    )
    whole = route[:1].repeat(2, axis=0)
    has_target = jnp.ones(2, jnp.bool_)
    learner_stops: Any = SimpleNamespace(route=route, target_route=whole, has_target=has_target)
    target_stops: Any = SimpleNamespace(route=whole, target_route=route, has_target=has_target)
    assert np.asarray(route_whole(learner_stops)).tolist() == [True, False]
    assert np.asarray(route_whole(target_stops)).tolist() == [True, False]


def test_a_route_link_into_a_part_a_walk_cannot_leave_is_left_out() -> None:
    # Area 0 is on a platform 40 up: the hull drops from it to area 1 but cannot climb back, so the drop
    # leads nowhere a walk could come back from. Areas 1 and 2 on the ground link both ways.
    field = build_field(
        CollisionMesh(*_box_mesh([(-300, -300, -20, 300, 300, 0), (-200, -100, 0, -60, 100, 40)])),
        np.array([-200.0, -200.0, 200.0, 200.0]),
        (-100.0, 300.0),
    )
    region: Any = SimpleNamespace(
        name="platform-and-floor",
        centers=np.array([[-100.0, 0.0, 40.0], [0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], np.float32),
        neighbors=[[1], [0, 2], [1]],
    )
    neighbors = np.array([[[1, -1], [0, 2], [1, -1]]], np.int32)
    hulls = (field.floors[None], field.free[None], field.origin[None], np.array([True]))
    links = route_links((region,), neighbors, hulls)
    assert links[0].tolist() == [[-1, -1], [-1, 2], [1, -1]]


def test_regions_sharing_a_name_but_not_their_areas_get_their_own_route_links() -> None:
    field = build_field(
        CollisionMesh(*_box_mesh([(-300, -300, -20, 300, 300, 0)])),
        np.array([-200.0, -200.0, 200.0, 200.0]),
        (-100.0, 300.0),
    )
    hulls = (field.floors[None], field.free[None], field.origin[None], np.array([True]))
    big: Any = SimpleNamespace(
        name="same",
        area_ids=(1, 2, 3),
        centers=np.array([[-100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], np.float32),
        neighbors=[[1], [0, 2], [1]],
    )
    small: Any = SimpleNamespace(
        name="same",
        area_ids=(1, 2),
        centers=np.array([[-100.0, 0.0, 0.0], [0.0, 0.0, 0.0]], np.float32),
        neighbors=[[1], [0]],
    )
    wide = route_links((big,), np.array([[[1, -1], [0, 2], [1, -1]]], np.int32), hulls)
    narrow = route_links((small,), np.array([[[1, -1], [0, -1]]], np.int32), hulls)
    assert wide[0].tolist() == [[1, -1], [0, 2], [1, -1]]
    assert narrow[0].tolist() == [[1, -1], [0, -1]]


def test_one_region_on_two_meshes_gets_its_own_route_links() -> None:
    bounds, heights = np.array([-200.0, -200.0, 200.0, 200.0]), (-100.0, 300.0)
    floor = (-300, -300, -20, 300, 300, 0)
    open_field = build_field(CollisionMesh(*_box_mesh([floor])), bounds, heights)
    walled = build_field(CollisionMesh(*_box_mesh([floor, (-60, -250, 0, -40, 250, 120)])), bounds, heights)
    region: Any = SimpleNamespace(
        name="one-region-two-meshes",
        area_ids=(1, 2),
        centers=np.array([[-100.0, 0.0, 0.0], [0.0, 0.0, 0.0]], np.float32),
        neighbors=[[1], [0]],
    )
    neighbors = np.array([[[1], [0]]], np.int32)

    def links(field: Any) -> list[list[int]]:
        hulls = (field.floors[None], field.free[None], field.origin[None], np.array([True]))
        return route_links((region,), neighbors, hulls)[0].tolist()  # type: ignore[no-any-return]

    assert links(open_field) == [[1], [0]]
    assert links(walled) == [[-1], [-1]]
    assert links(open_field) == [[1], [0]]


def _floor_field(boxes: list[tuple[float, ...]]) -> tuple[Any, ...]:
    field = build_field(
        CollisionMesh(*_box_mesh([(-300, -300, -20, 300, 300, 0), *boxes])),
        np.array([-200.0, -200.0, 200.0, 200.0]),
        (-100.0, 300.0),
    )
    return (field.floors, field.free, field.origin)


def test_the_step_mover_walks_open_ground_and_stops_at_a_wall() -> None:
    start = np.array([[0.0, 0.0, 0.0]], np.float32)
    end = np.array([[150.0, 0.0, 0.0]], np.float32)
    open_ground = mover_passes(_floor_field([]), start, end, step=25.0, reach=8.0)
    walled = mover_passes(_floor_field([(70, -150, 0, 80, 150, 80)]), start, end, step=25.0, reach=8.0)
    assert open_ground.tolist() == [True]
    assert walled.tolist() == [False]
    # Within the reach of the end counts: the wall leaves the mover 40 units short, so a reach of 60 passes.
    near = mover_passes(_floor_field([(70, -150, 0, 80, 150, 80)]), start, end, step=25.0, reach=100.0)
    assert near.tolist() == [True]


def _pocket_field() -> tuple[Any, ...]:
    # A wall at x 8..12 (to y 40) with a doorway above it, and a bar over the south-west corner of the first
    # area's rectangle that stops a hull there from reaching the doorway.
    return _floor_field([(8, -200, 0, 12, 40, 80), (-40, 32, 0, 4, 36, 80)])


_BOTH = [(0, 1), (1, 0)]
_POCKET_CENTERS = np.array([[0.0, 60.0, 0.0], [50.0, 60.0, 0.0]], np.float32)
_POCKET_BOUNDS = np.array([[-25.0, 0.0, 25.0, 120.0], [25.0, 0.0, 75.0, 120.0]], np.float32)


def test_a_link_is_left_out_when_the_mover_cannot_walk_it_from_a_corner_of_the_area() -> None:
    grid = _pocket_field()
    # From the centre the way through the doorway is open, and the hull stands in that corner.
    assert passable_links(grid, _POCKET_CENTERS, _BOTH).tolist() == [True, True]
    assert _standing(grid, np.array([[-20.0, 12.0, 0.0]], np.float32)).tolist() == [True]
    assert passable_links(grid, _POCKET_CENTERS, _BOTH, _POCKET_BOUNDS).tolist() == [False, False]


def test_a_link_with_no_wall_near_it_is_kept_when_its_corners_are_walked() -> None:
    grid = _floor_field([])
    assert passable_links(grid, _POCKET_CENTERS, _BOTH, _POCKET_BOUNDS).tolist() == [True, True]


def test_the_mover_walk_uses_the_environments_reach_and_tick() -> None:
    assert hullroutes.MOVER_REACH == REACH_RADIUS
    assert Level0Config().dt == hullroutes.MOVER_DT
