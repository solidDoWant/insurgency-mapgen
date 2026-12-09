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

from mapgen.sim.hullfield import STANCE_HEIGHTS, hull_move_substeps, hull_moves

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
