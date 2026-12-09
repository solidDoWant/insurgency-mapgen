"""A region's areas carry the height of the mesh floor under each grid point, also on a slope."""

from __future__ import annotations

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.map import SimArea, SimMap, visibility_matrix
from mapgen.sim.regions import FLOOR_REACH_DOWN, SIGHT_GRID, RegionSource


def _ramp() -> CollisionMesh:
    """A floor over x in [0, 100] that rises 1 unit per unit of x."""
    vertices = [(0, -50, 0), (100, -50, 100), (100, 50, 100), (0, 50, 0)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def _source(corners: tuple[float, float, float, float], centre_z: float, mesh: CollisionMesh) -> RegionSource:
    xy = ((0.0, -50.0), (100.0, -50.0), (100.0, 50.0), (0.0, 50.0))
    c = tuple((x, y, z) for (x, y), z in zip(xy, corners, strict=True))
    area = SimArea(1, (50.0, 0.0, centre_z), 0, (c[0], c[1], c[2], c[3]), None)
    sim = SimMap("t", None, (area,), (), visibility_matrix([1], {}), ())
    return RegionSource(sim, mesh)


def test_floor_below_finds_the_surface_under_each_point() -> None:
    found = _ramp().floor_below([(25, 0, 80), (75, 10, 200), (500, 0, 50)])
    assert found[0] == 25.0
    assert found[1] == 75.0
    assert np.isnan(found[2])


def test_the_floor_grid_follows_a_slope_that_rises_more_than_the_probe_reach() -> None:
    grid = _source((-10, 90, 90, -10), 40.0, _ramp()).floor_grid(1)
    assert grid.shape == (SIGHT_GRID, SIGHT_GRID)
    assert np.allclose(grid, np.linspace(0, 100, SIGHT_GRID)[:, None] * np.ones(SIGHT_GRID))


def test_the_floor_grid_keeps_the_area_height_where_the_mesh_has_no_floor_near() -> None:
    # The mesh floor is a full reach and more below the area's surface.
    low = CollisionMesh([(0, -50, 0), (100, -50, 0), (100, 50, 0), (0, 50, 0)], [(0, 1, 2), (0, 2, 3)])
    height = FLOOR_REACH_DOWN + 1.0
    grid = _source((height,) * 4, height, low).floor_grid(1)
    assert np.all(grid == height)
