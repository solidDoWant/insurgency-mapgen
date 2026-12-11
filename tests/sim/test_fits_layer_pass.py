"""`hullfield._fits_by_cell` reduces the layers of each cell once; it must read what `_fits` reads."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import hullfield


def test_a_fit_reads_the_same_as_a_reduction_over_every_layer() -> None:
    rng = np.random.default_rng(7)
    nx = ny = 12
    floors = np.sort(rng.integers(0, 5, (nx, ny, 4)).astype(np.float32) * 9.0, axis=-1)
    floors[..., 1:][rng.random((nx, ny, 3)) < 0.5] = -np.inf
    floors[..., 0][rng.random((nx, ny)) < 0.03] = -np.inf
    free = rng.integers(7, 16, (nx, ny, 4)).astype(np.float32) * 8.0
    grid = (jnp.asarray(floors), jnp.asarray(free), jnp.asarray([0.0, 0.0, 0.0], jnp.float32))
    points = rng.uniform(10.0, 86.0, (400, 2)).astype(np.float32)
    feet = (rng.integers(0, 3, 400) * 9.0).astype(np.float32)
    heights = rng.choice([24.0, 49.0, 75.0], 400).astype(np.float32)

    def both(z: Any, xy: Any, h: Any) -> tuple[Any, Any, Any, Any]:
        mine = hullfield._fits_by_cell(grid, z, xy, h, hullfield.STEP_HEIGHT)
        theirs = hullfield._fits(grid, z, xy, h, hullfield.STEP_HEIGHT)
        return (*mine, *theirs)

    ok, support, ok_ref, support_ref = (np.asarray(a) for a in jax.vmap(both)(feet, points, heights))
    assert ok_ref.any()
    assert not ok_ref.all()
    assert np.array_equal(ok, ok_ref)
    assert np.array_equal(support, support_ref)
