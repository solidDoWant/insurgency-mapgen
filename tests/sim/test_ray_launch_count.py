"""The ray cast's compiled form, counted on the CPU as a stand-in for GPU launches."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import hlocount, hullfield, rays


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


def _march(grid: tuple[Any, ...], position: jax.Array, yaw: float, count: int) -> tuple[np.ndarray, ...]:
    """The ring read one sample, ray and stance at a time with the hull fit test, as a cast is defined."""
    reach = np.asarray(rays.reach_samples())
    out: list[list[float]] = [[], [], []]
    angles = jnp.deg2rad(jnp.float32(yaw)) + jnp.arange(count) * (2 * jnp.pi / count)
    for slot in range(count):
        direction = jnp.stack([jnp.cos(angles[slot]), jnp.sin(angles[slot])])
        runs = []
        for height in np.asarray(rays.stance_heights()):
            z, low, far = position[2], position[2], jnp.float32(0.0)
            for distance in reach:
                ok, support = hullfield._fits(
                    grid, z, position[:2] + direction * distance, height, hullfield.STEP_HEIGHT
                )
                if not bool(ok):
                    break
                z, low, far = support, jnp.minimum(low, support), distance
            runs.append((far, low - position[2]))
        out[0].append(float(runs[0][0]))
        out[1].append(float(runs[0][1]))
        out[2].append(float(runs[1][0]))
    return tuple(np.asarray(v, np.float32) for v in out)


def test_the_cast_reads_the_same_runs_as_a_sample_by_sample_march_on_a_packed_field() -> None:
    # Open ground in 4-cell blocks: some a step up, some a wall, some under a low roof (crouch only), some
    # with a floor overhead, some a drop.
    rng = np.random.default_rng(7)
    blocks = rng.choice(6, (2, 30, 30), p=[0.9, 0.03, 0.02, 0.02, 0.02, 0.01]).repeat(4, 1).repeat(4, 2)
    floors = np.full((*blocks.shape, hullfield.LAYERS), -np.inf, np.float32)
    free = np.zeros(floors.shape, np.float32)
    floors[..., 0] = np.select([blocks == 1, blocks == 2, blocks == 5], [16.0, 96.0, -48.0], 0.0)
    free[..., 0] = np.select([blocks == 3, blocks == 4], [60.0, 150.0], 400.0)
    floors[..., 1] = np.where(blocks == 4, 160.0, -np.inf)
    free[..., 1] = 400.0
    table, corners = hullfield.pack_fields(floors, free, np.full((2, 2), -480.0, np.float32))
    grid = (jnp.asarray(table), None, jnp.asarray(corners[1]), jnp.int32(1))
    count = 8
    reads: list[tuple[np.ndarray, ...]] = []
    for x, y, yaw in ((4.0, 4.0, 0.0), (37.0, -52.0, 71.0), (-120.0, 90.0, 200.0), (150.0, 180.0, 300.0)):
        position = jnp.asarray([x, y, 0.0], jnp.float32)
        dist, floor, low = (np.asarray(v) for v in rays.cast(grid, position, jnp.float32(yaw), count))
        far, drop, crouched = _march(grid, position, yaw, count)
        assert np.array_equal(dist, far / rays.RANGE)
        assert np.array_equal(floor, np.clip(drop / rays.FLOOR_SCALE, -1.0, 1.0))
        assert np.array_equal(low, np.maximum(crouched - far, 0.0) / rays.RANGE)
        reads.append((dist, floor, low))
    dists, floors_read, lows = (np.concatenate(v) for v in zip(*reads, strict=True))
    # The field gives the march something to read: open and cut runs, drops, crouched runs.
    assert (dists == 1.0).any()
    assert (dists < 1.0).any()
    assert (floors_read < 0).any()
    assert (lows > 0).any()


def test_the_ring_reads_the_field_once_per_sample_for_both_stances() -> None:
    counts = hlocount.ray_cast_launches()
    assert counts["whiles"] == 1
    assert counts["launches"] <= 250
    assert counts["bytes"] <= 2_000_000
