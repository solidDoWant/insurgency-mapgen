"""A bot's height follows the ground under it, not a straight line to its goal."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0env import on_ground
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
        link_floors=jnp.asarray(link_floors, jnp.float32),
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
