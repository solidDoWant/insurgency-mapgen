"""The floors along every vertical ray of a hull field are found in a few array steps, not one loop per ray."""

from __future__ import annotations

import numpy as np

from mapgen.sim.hullfield import LAYERS, OPEN, _fill_layers


def test_the_steps_to_fill_a_field_follow_the_hits_on_one_ray_not_the_number_of_rays() -> None:
    nx = ny = 300
    cells = nx * ny
    # Two faces: a floor that faces up (walkable) and a ceiling over it that faces down.
    crossing = np.array([1, -1], np.int64)
    walkable = np.array([True, False])
    rays = np.repeat(np.arange(cells, dtype=np.int64), 2)
    heights = np.tile([100.0, 0.0], cells)
    faces = np.tile(np.array([1, 0], np.int64), cells)
    floors = np.full((nx, ny, LAYERS), -np.inf, np.float32)
    free = np.zeros((nx, ny, LAYERS), np.float32)
    steps = _fill_layers(
        floors=floors, free=free, rays=rays, heights=heights, faces=faces, crossing=crossing, walkable=walkable, ny=ny
    )
    assert steps == 2
    assert np.all(floors[..., 0] == 0.0)
    assert np.all(free[..., 0] == 100.0)
    assert np.all(np.isneginf(floors[..., 1:]))


def test_the_highest_floors_are_kept_lowest_first_and_open_sky_is_free_height_open() -> None:
    # One ray: five floors (each an up face over open space, 30 apart from 0 to 120), highest first.
    crossing = np.array([0], np.int64)
    walkable = np.array([True])
    heights = np.array([120.0, 90.0, 60.0, 30.0, 0.0])
    faces = np.zeros(5, np.int64)
    floors = np.full((1, 1, LAYERS), -np.inf, np.float32)
    free = np.zeros((1, 1, LAYERS), np.float32)
    # A displacement (step 0) face: it is a floor and the ceiling over the next one, so each has 30 free.
    steps = _fill_layers(
        floors=floors,
        free=free,
        rays=np.zeros(5, np.int64),
        heights=heights,
        faces=faces,
        crossing=crossing,
        walkable=walkable,
        ny=1,
    )
    assert steps == 5
    assert list(floors[0, 0]) == [30.0, 60.0, 90.0, 120.0]
    assert list(free[0, 0]) == [30.0, 30.0, 30.0, OPEN]
