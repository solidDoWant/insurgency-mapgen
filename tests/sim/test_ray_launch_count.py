"""The ray cast's compiled form, counted on the CPU as a stand-in for GPU launches."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from mapgen.sim import hlocount, rays


def test_the_count_sees_the_fusions_of_a_compiled_function() -> None:
    counts = hlocount.count_launches(lambda x: jnp.sin(x) @ jnp.cos(x).T, jnp.ones((4, 4)))
    assert counts["fusions"] >= 1
    assert counts["instructions"] > counts["fusions"]


def test_both_stances_march_in_one_loop() -> None:
    both = hlocount.ray_cast_launches(32)
    assert both["fusions"] <= 22
    assert both["instructions"] <= 700


def test_the_crouched_stance_changes_the_rays_only_through_the_low_run() -> None:
    grid = (jnp.zeros((8, 8, 1), jnp.float32), jnp.full((8, 8, 1), 1e3, jnp.float32), jnp.zeros(3, jnp.float32))
    args = (grid, jnp.zeros(3, jnp.float32), jnp.float32(10), 16)
    full = rays.cast(*args)
    stand = rays.cast(*args, heights=rays.stance_heights(False))
    assert np.array_equal(np.asarray(full[0]), np.asarray(stand[0]))
    assert np.array_equal(np.asarray(full[1]), np.asarray(stand[1]))
