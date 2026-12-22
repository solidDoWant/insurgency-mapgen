"""The ray cast's compiled form, counted on the CPU as a stand-in for GPU launches."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import hlocount, rays


def test_the_count_sees_the_fusions_of_a_compiled_function() -> None:
    counts = hlocount.count_launches(lambda x: jnp.sin(x) @ jnp.cos(x).T, jnp.ones((4, 4)))
    assert counts["fusions"] >= 1
    assert counts["instructions"] > counts["fusions"]


def _loop(trips: int) -> dict[str, int]:
    def run(x: jax.Array) -> Any:
        return jax.lax.fori_loop(0, trips, lambda i, v: jnp.sin(v * i), x)

    return hlocount.count_launches(run, jnp.ones(1000, jnp.float32))


def test_a_loop_body_counts_once_per_trip() -> None:
    short, long = _loop(100), _loop(200)
    assert short["whiles"] == long["whiles"] == 1
    assert short["unknown_trips"] == long["unknown_trips"] == 0
    assert long["launches"] - short["launches"] >= 100
    # Each trip reads and writes the 4,000-byte vector at least once.
    assert long["bytes"] - short["bytes"] >= 100 * 2 * 4000


def _gather(size: int) -> dict[str, int]:
    return hlocount.count_launches(lambda t, i: t[i] * 2.0, jnp.ones(size, jnp.float32), jnp.arange(8))


def test_a_gather_counts_the_cells_read_not_the_whole_table() -> None:
    small, large = _gather(1_000), _gather(1_000_000)
    assert large["bytes"] == small["bytes"]
    assert large["bytes"] < 1_000


def test_the_ray_cast_count_does_not_grow_with_the_field() -> None:
    assert hlocount.ray_cast_launches(size=8) == hlocount.ray_cast_launches(size=128)


def test_the_crouched_stance_changes_the_rays_only_through_the_low_run() -> None:
    grid = (jnp.zeros((8, 8, 1), jnp.float32), jnp.full((8, 8, 1), 1e3, jnp.float32), jnp.zeros(3, jnp.float32))
    args = (grid, jnp.zeros(3, jnp.float32), jnp.float32(10), 16)
    full = rays.cast(*args)
    stand = rays.cast(*args, heights=rays.stance_heights(False))
    assert np.array_equal(np.asarray(full[0]), np.asarray(stand[0]))
    assert np.array_equal(np.asarray(full[1]), np.asarray(stand[1]))


def test_a_loop_kernel_reports_its_work_per_launch() -> None:
    counts = _loop(100)
    # The loop body takes the sine of 1,000 values each trip.
    assert counts["heaviest_flops"] >= 1000
    assert counts["heaviest_bytes"] >= 2 * 4000
    assert counts["flops"] >= 100 * counts["heaviest_flops"]


def test_no_kernel_of_the_trainers_ray_cast_gets_heavier() -> None:
    # The heaviest launch in the march of the full ring, as measured on the cast that the 4090 profiles
    # found fastest. Casts that made fewer, heavier kernels were slower on the GPU.
    full = hlocount.trainer_ray_casts()["full"]
    assert full["heaviest_bytes"] <= 25_892
    # One more for each of the 32 rays: a hull needs `hullfield.CLEARANCE` under a roof, as in the game.
    assert full["heaviest_flops"] <= 70_368 + 32
