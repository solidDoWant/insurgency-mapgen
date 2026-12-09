"""A bot's height follows the ground under it, not a straight line to its goal."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0env import on_ground


def _ground(centers: list[list[float]], links: list[list[int]], half_width: float = 10.0) -> Any:
    return SimpleNamespace(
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
