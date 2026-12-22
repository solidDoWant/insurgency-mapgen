"""The nav area a point stands in: the grid lookup gives what a test of every area gives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import areagrid
from mapgen.sim.jaxbatch import next_power_of_two


def _areas(seed: int, slope: float) -> tuple[np.ndarray, np.ndarray]:
    """Areas on a 25-unit grid over three storeys, with gaps, overlaps and, with `slope`, uneven corners."""
    rng = np.random.default_rng(seed)
    count = 160
    low = rng.integers(-24, 24, size=(count, 2)) * 25.0
    rects = np.concatenate([low, low + rng.integers(1, 9, size=(count, 2)) * 25.0], axis=1)
    floor = rng.choice([-140.0, 0.0, 12.0, 136.0], size=(count, 1))
    return rects, floor + rng.uniform(-slope, slope, size=(count, 4))


def _points(rects: np.ndarray, heights: np.ndarray, seed: int) -> np.ndarray:
    """Points on the areas and their corners, near them, high over them and far outside the map."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(rects), size=400)
    corner = np.concatenate([rects[pick, :2], heights[pick, :1]], axis=1)
    middle = np.concatenate([(rects[pick, :2] + rects[pick, 2:]) / 2, heights[pick, :1]], axis=1)
    near = middle + rng.normal(size=(400, 3)) * [90, 90, 50]
    wide = rng.uniform([-1500, -1500, -700], [1500, 1500, 900], size=(400, 3))
    return np.concatenate([corner, middle, near, wide]).astype(np.float32)


@pytest.mark.parametrize("slope", [0.0, 20.0])
def test_the_grid_finds_the_area_a_test_of_every_area_finds(slope: float) -> None:
    rects, heights = _areas(5, slope)
    grid = jax.tree.map(jnp.asarray, areagrid.area_grid(rects, heights))
    assert grid is not None
    points = jnp.asarray(_points(rects, heights, 6))
    r, h = jnp.asarray(rects, jnp.float32), jnp.asarray(heights, jnp.float32)
    every = np.asarray(jax.jit(areagrid.area_at)(None, r, h, len(rects), points))
    found = np.asarray(jax.jit(areagrid.area_at)(grid, r, h, len(rects), points))
    # On the border of two sloped areas both have the point's floor, and float rounding picks one.
    a, b = (np.asarray(areagrid.height_at(r[k], h[k], points[:, :2])) for k in (every, found))
    tied = (np.abs(a - b) < 1e-3) & (slope > 0)
    assert ((every == found) | tied).all()
    assert (every == found).mean() > 0.95


def test_a_padded_grid_gives_the_same_areas() -> None:
    rects, heights = _areas(7, 0.0)
    points = jnp.asarray(_points(rects, heights, 8))
    plain = jax.tree.map(jnp.asarray, areagrid.area_grid(rects, heights))
    padded = jax.tree.map(jnp.asarray, areagrid.area_grid(rects, heights, next_power_of_two))
    assert plain is not None
    assert padded is not None
    assert padded.near.count.shape[0] == next_power_of_two(plain.near.count.shape[0] - 1) + 1
    r, h = jnp.asarray(rects, jnp.float32), jnp.asarray(heights, jnp.float32)
    at = jax.jit(areagrid.area_at)
    assert (np.asarray(at(plain, r, h, len(r), points)) == np.asarray(at(padded, r, h, len(r), points))).all()


def test_a_small_map_has_no_grid() -> None:
    rects, heights = _areas(9, 0.0)
    assert areagrid.area_grid(rects[: areagrid.DIRECT_AREAS], heights[: areagrid.DIRECT_AREAS]) is None
