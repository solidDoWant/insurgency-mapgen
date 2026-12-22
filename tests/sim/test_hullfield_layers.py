"""The floors along every vertical ray of a hull field are found in a few array steps, not one loop per ray."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from mapgen.sim import hullfield
from mapgen.sim.hullfield import _HITS_BLOCK, _MIN_ROWS, LAYERS, OPEN, _fill_layers, _scan_layers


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


def _fill_layers_by_pairs(
    *,
    floors: np.ndarray,
    free: np.ndarray,
    rays: np.ndarray,
    heights: np.ndarray,
    faces: np.ndarray,
    crossing: np.ndarray,
    walkable: np.ndarray,
    ny: int,
) -> int:
    """The fill as it was before its block indexing was simplified: kept as the reference the new one must match."""
    if len(rays) == 0:
        return 0
    first = np.flatnonzero(np.concatenate([[True], rays[1:] != rays[:-1]]))
    ray_ids = rays[first]
    sizes = np.diff(np.concatenate([first, [len(rays)]]))
    count, deepest = len(ray_ids), int(sizes.max())
    found = np.zeros(count, np.int64)
    kept_z = np.zeros((count, LAYERS))
    kept_room = np.zeros((count, LAYERS))
    steps = crossing[faces]
    rounded = np.round(heights, 3)
    # A ray down the edge that two halves of one side share meets both.
    repeat = np.zeros(len(rays), np.bool_)
    for k in range(1, len(rays)):
        repeat[k] = rays[k] == rays[k - 1] and rounded[k] == rounded[k - 1] and steps[k] == steps[k - 1] != 0
    walk = walkable[faces]
    bucket = np.ceil(np.log2(sizes)).astype(np.int64)
    with jax.enable_x64(True):
        for level in np.unique(bucket):
            width = 1 << int(level)
            members = np.flatnonzero(bucket == level)
            rows = max(1, _HITS_BLOCK // width)
            for start in range(0, len(members), rows):
                part = members[start : start + rows]
                height = min(rows, max(_MIN_ROWS, 1 << max(len(part) - 1, 0).bit_length()))
                row = np.repeat(np.arange(len(part)), sizes[part])
                rank = np.arange(len(row)) - np.repeat(np.cumsum(sizes[part]) - sizes[part], sizes[part])
                at = first[part][row] + rank
                block_step = np.zeros((width, height), np.int64)
                block_z = np.zeros((width, height), np.float64)
                block_repeat = np.zeros((width, height), np.bool_)
                block_walk = np.zeros((width, height), np.bool_)
                block_valid = np.zeros((width, height), np.bool_)
                block_step[rank, row] = steps[at]
                block_z[rank, row] = heights[at]
                block_repeat[rank, row] = repeat[at]
                block_walk[rank, row] = walk[at]
                block_valid[rank, row] = True
                out = _scan_layers(
                    jax.device_put(block_step),
                    jax.device_put(block_z),
                    jax.device_put(block_repeat),
                    jax.device_put(block_walk),
                    jax.device_put(block_valid),
                )
                found[part], kept_z[part], kept_room[part] = (np.asarray(o)[: len(part)] for o in out)
    kept = np.minimum(found, LAYERS)
    for slot in range(LAYERS):
        has = kept > slot
        source = np.where(has, kept - 1 - slot, 0)
        i, j = np.divmod(ray_ids[has], ny)
        floors[i, j, slot] = kept_z[np.flatnonzero(has), source[has]]
        free[i, j, slot] = kept_room[np.flatnonzero(has), source[has]]
    return deepest


def _scene(seed: int) -> dict[str, np.ndarray]:
    """Rays with 0 to 14 hits each at heights on a coarse grid (so many ties), over faces that enter, leave and
    do not change a solid, walkable or not."""
    rng = np.random.default_rng(seed)
    nx, ny = 40, 50
    crossing = np.array([1, -1, 0, 0, 1, -1], np.int64)
    walkable = np.array([True, False, True, False, True, True])
    ray_list, height_list, face_list = [], [], []
    for cell in range(nx * ny):
        n = 0 if cell % 7 == 0 else int(rng.integers(1, 15))
        if cell % 11 == 0:
            n = 14
        ray_list += [cell] * n
        # Alternating enter/leave faces give stacked floors; the coarse grid makes equal heights common.
        height_list += sorted(rng.integers(0, 30, n) * 10.0, reverse=True)
        face_list += list(rng.integers(0, len(crossing), n))
    return {
        "rays": np.array(ray_list, np.int64),
        "heights": np.array(height_list, np.float64),
        "faces": np.array(face_list, np.int64),
        "crossing": crossing,
        "walkable": walkable,
    }


@pytest.mark.parametrize("in_flight", [0, 1, 8])
def test_the_fill_matches_the_fill_by_row_and_rank_pairs_on_ties_gaps_and_full_layers(
    in_flight: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Zero and one queued scan read results back inside the loop; eight leaves every one for the final drain.
    monkeypatch.setattr(hullfield, "_SCANS_IN_FLIGHT", in_flight)
    scene = _scene(7)
    nx, ny = 40, 50
    results = []
    for fill in (_fill_layers_by_pairs, _fill_layers):
        floors = np.full((nx, ny, LAYERS), -np.inf, np.float32)
        free = np.zeros((nx, ny, LAYERS), np.float32)
        deepest = fill(floors=floors, free=free, ny=ny, **scene)
        results.append((deepest, floors, free))
    (d0, f0, r0), (d1, f1, r1) = results
    assert d0 == d1 == 14
    assert np.array_equal(f0, f1)
    assert np.array_equal(r0, r1)
    # The scene really exercises the cases: cells with no hits, empty layers and every layer used.
    assert np.isneginf(f1[0, 7]).all()
    assert np.isfinite(f1[..., LAYERS - 1]).any()
    assert np.isneginf(f1[..., LAYERS - 1]).any()
