"""The batched hull move costs the same whatever the field's size and runs no loop on the device.

A loop's condition goes to the host on every pass on a GPU, and a bot that reads its map's field through a
slice of that field gets a copy of the whole field: both made the level-0 step several times slower on the GPU.
The CPU shows both in the compiled program, so these checks do not need a GPU or a timer.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.hullfield import STANCE_HEIGHTS, SUBSTEPS, hull_move, hull_move_substeps, hull_moves

BOTS = 64
MAPS = 3


def _field(cells: int) -> tuple[jax.Array, jax.Array]:
    """`MAPS` flat fields of `cells` x `cells`: one floor at height 0, open above it."""
    floors = np.full((MAPS, cells, cells, 4), -np.inf, np.float32)
    free = np.zeros((MAPS, cells, cells, 4), np.float32)
    floors[..., 0], free[..., 0] = 0.0, 1e4
    return jnp.asarray(floors), jnp.asarray(free)


def _batch(floors: jax.Array, free: jax.Array) -> tuple[Any, ...]:
    rng = np.random.default_rng(0)
    starts = np.c_[rng.uniform(40.0, 200.0, (BOTS, 2)), np.zeros(BOTS)].astype(np.float32)
    return (
        floors,
        free,
        jnp.asarray(np.arange(BOTS) % MAPS, jnp.int32),
        jnp.zeros((BOTS, 2), jnp.float32),
        jnp.asarray(starts),
        jnp.asarray(starts + np.array([20.0, 10.0, 0.0], np.float32)),
        jnp.full(BOTS, STANCE_HEIGHTS[0], jnp.float32),
        jnp.ones(BOTS, jnp.bool_),
    )


def _substeps_batch(*args: Any) -> jax.Array:
    """Per-bot `hull_move_substeps`, the way the per-episode step calls it: the grid names the map."""
    floors, free, maps, origins, starts, ends, heights, _ = args

    def one(m: Any, origin: Any, start: Any, end: Any, height: Any) -> jax.Array:
        return hull_move_substeps((floors, free, origin, m), start, end, height)

    moved: jax.Array = jax.vmap(one)(maps, origins, starts, ends, heights)
    return moved


MOVERS: list[Callable[..., jax.Array]] = [hull_moves, _substeps_batch]


def _compiled(mover: Callable[..., jax.Array], cells: int) -> Any:
    return jax.jit(mover).lower(*_batch(*_field(cells))).compile()


@pytest.mark.parametrize("mover", MOVERS, ids=["batch", "per_bot"])
def test_the_hull_moves_scratch_memory_does_not_grow_with_the_field(mover: Callable[..., jax.Array]) -> None:
    small = _compiled(mover, 40).memory_analysis().temp_size_in_bytes
    large = _compiled(mover, 400).memory_analysis().temp_size_in_bytes
    assert large == small


def test_the_batched_hull_move_runs_no_loop_on_the_device() -> None:
    assert " while(" not in _compiled(hull_moves, 40).as_text()


# The hull mover's bytes accessed for `_batch` on a 40-cell field (CPU cost model), with a short margin. The
# whole move and the first part of the split move share 4 of their 7 footprints, tested once.
HULL_MOVES_BYTES = 4_900_000


def test_the_batched_hull_move_tests_each_shared_footprint_once() -> None:
    cost = _compiled(hull_moves, 40).cost_analysis()
    cost = cost[0] if isinstance(cost, list) else cost
    assert cost["bytes accessed"] <= HULL_MOVES_BYTES


def _split_move_as_whole_moves(grid: tuple[Any, ...], start: Any, end: Any, height: Any) -> jax.Array:
    """The split move as `SUBSTEPS` calls of `hull_move`, each toward the point a part further on: its tries
    take the part as the difference of those points, so they can differ from the batch mover's by rounding."""
    part = (end[:2] - start[:2]) / SUBSTEPS
    here: jax.Array = start
    for _ in range(SUBSTEPS):
        here = hull_move(grid, here, here.at[:2].add(part), height)
    return here


def _moves_as_whole_moves(*args: Any) -> jax.Array:
    floors, free, maps, origins, starts, ends, heights, active = args

    def one(m: Any, origin: Any, start: Any, end: Any, height: Any) -> tuple[jax.Array, jax.Array]:
        grid = (floors, free, origin, m)
        return hull_move(grid, start, end, height), _split_move_as_whole_moves(grid, start, end, height)

    moved, stepped = jax.vmap(one)(maps, origins, starts, ends, heights)
    blocked = active & (jnp.linalg.norm(moved[:, :2] - ends[:, :2], axis=-1) > 1e-2)
    result: jax.Array = jnp.where(blocked[:, None], stepped, moved)
    return result


def test_bots_walking_stairs_end_where_split_whole_moves_put_them() -> None:
    # Steps 8 high and 8 deep from x 20: bots walking up and across them are blocked and split their moves.
    floors = np.full((1, 60, 60, 4), -np.inf, np.float32)
    free = np.zeros((1, 60, 60, 4), np.float32)
    x = np.arange(60) * 8.0
    floors[0, :, :, 0] = np.clip(np.floor((x[:, None] - 12.0) / 8.0) * 8.0, 0.0, 64.0)
    free[0, :, :, 0] = 1e4
    rng = np.random.default_rng(1)
    here = np.c_[rng.uniform(40.0, 400.0, (BOTS, 2)), np.zeros(BOTS)].astype(np.float32)
    here[:, 2] = floors[0, (here[:, 0] // 8).astype(int), (here[:, 1] // 8).astype(int), 0]
    heading = rng.uniform(0.0, 2 * np.pi, BOTS)
    step = np.c_[17.0 * np.cos(heading), 17.0 * np.sin(heading), np.zeros(BOTS)].astype(np.float32)
    batch = (jnp.asarray(floors), jnp.asarray(free), jnp.zeros(BOTS, jnp.int32), jnp.zeros((BOTS, 2), jnp.float32))
    rest = (jnp.full(BOTS, STANCE_HEIGHTS[0], jnp.float32), jnp.ones(BOTS, jnp.bool_))
    new, old = jnp.asarray(here), jnp.asarray(here)
    blocked = 0
    for _ in range(20):
        new_end, old_end = new + step, old + step
        new = jax.jit(hull_moves)(*batch, new, new_end, *rest)
        old = jax.jit(_moves_as_whole_moves)(*batch, old, old_end, *rest)
        assert float(jnp.max(jnp.abs(new - old))) <= 0.01
        new_blocked = jnp.linalg.norm(new[:, :2] - new_end[:, :2], axis=-1) > 1e-2
        old_blocked = jnp.linalg.norm(old[:, :2] - old_end[:, :2], axis=-1) > 1e-2
        assert bool(jnp.all(new_blocked == old_blocked))
        blocked += int(jnp.sum(new_blocked))
        assert bool(jnp.all(jnp.isfinite(new) == jnp.isfinite(old)))
    # The walls stopped bots in many ticks, so the split moves were compared too.
    assert blocked > BOTS
