"""A bot's height follows the ground under it, not a straight line to its goal."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0env import on_ground


def _ground(
    centers: list[list[float]],
    links: list[list[int]],
    half_width: float = 10.0,
    bounds: list[list[float]] | None = None,
    floors: np.ndarray[Any, Any] | None = None,
) -> Any:
    return SimpleNamespace(
        bounds=jnp.asarray(bounds if bounds is not None else np.zeros((len(centers), 4)), jnp.float32),
        floors=jnp.asarray(floors if floors is not None else np.zeros((len(centers), 5, 5)), jnp.float32),
        centers=jnp.asarray(centers, jnp.float32),
        area_count=jnp.int32(len(centers)),
        links=jnp.asarray(links, jnp.int32),
        half_width=jnp.float32(half_width),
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


def _corner() -> Any:
    # An L: area 0 runs along x, area 1 runs up y from its far end; the rectangles touch. The strip between their
    # centres cuts the inside corner, where the map has a wall.
    return _ground(
        [[50, 10, 0], [90, 70, 0]],
        [[1], [0]],
        half_width=20.0,
        bounds=[[0, 0, 100, 20], [80, 20, 100, 120]],
    )


def test_a_corner_cut_between_touching_areas_is_pulled_onto_the_nearer_area() -> None:
    out = np.asarray(on_ground(_corner(), jnp.asarray([65.0, 38.0, 0.0])))
    assert np.allclose(out[:2], [80.0, 38.0])


def test_a_point_on_an_area_rectangle_is_not_moved() -> None:
    out = np.asarray(on_ground(_corner(), jnp.asarray([85.0, 38.0, 0.0])))
    assert np.allclose(out[:2], [85.0, 38.0])


def test_a_point_on_the_disc_of_a_narrow_area_is_pulled_onto_its_rectangle() -> None:
    ground = _ground([[50, 5, 0]], [[-1]], half_width=20.0, bounds=[[0, 0, 100, 10]])
    out = np.asarray(on_ground(ground, jnp.asarray([50.0, 15.0, 0.0])))
    assert np.allclose(out[:2], [50.0, 10.0])


def test_a_corner_cut_over_a_third_area_stays_on_it() -> None:
    # A third area fills the inside corner: the strip there is ground.
    ground = _ground(
        [[50, 10, 0], [90, 70, 0], [40, 70, 0]],
        [[1], [0], [-1]],
        half_width=20.0,
        bounds=[[0, 0, 100, 20], [80, 20, 100, 120], [0, 20, 80, 120]],
    )
    out = np.asarray(on_ground(ground, jnp.asarray([65.0, 38.0, 0.0])))
    assert np.allclose(out[:2], [65.0, 38.0])
