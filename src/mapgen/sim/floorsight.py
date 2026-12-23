"""Whether an agent's eye has a clear line to small things on the floor, as functions on the device."""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import breakage
from mapgen.sim.sight import eye_line_clear

# The lines that are cast at once.
BLOCK: Final = 2048


def lines(grid: tuple[Any, ...], table: Any, eyes: Any, ends: Any, taken: Any) -> Any:
    """N: no wall is between each of `eyes` (N x 3) and its end (N x 3). The line stops a cell before the end, so what a
    thing leans on does not hide it. `table` are the breakable boards of the map and `taken` (N x boards) their damage in
    the round of each line; None without them."""
    gap = eyes - ends
    short = jnp.minimum(grid[1][3] / jnp.maximum(jnp.linalg.norm(gap, axis=-1, keepdims=True), 1.0), 1.0)

    def clear(eye: Any, end: Any, broken: Any) -> Any:
        return eye_line_clear(grid, eye, end) | breakage.past_boards(table, 0, broken, eye, end, grid)

    return jax.vmap(clear)(eyes, ends + gap * short, taken)


def wanted_lines(grid: tuple[Any, ...], table: Any, *, eyes: Any, ends: Any, wanted: Any, taken: Any) -> Any:
    """R x P x C: `lines` from `eyes` (R x P x 3) to `ends` (R x C x 3), False where `wanted` (R x P x C) is. Only the
    wanted lines are cast, `BLOCK` at a time, so few of them cost little however large the arrays are."""
    flat = wanted.reshape(-1)
    size = flat.shape[0]
    block = min(BLOCK, size)
    if size == 0:
        return wanted
    # The wanted lines come first, in their order; `size` stands behind them.
    places = jnp.nonzero(flat, size=size, fill_value=size)[0]
    count = flat.sum()

    def cast(state: tuple[Any, Any]) -> tuple[Any, Any]:
        first, found = state
        # The last block can go back over lines that are done: they get the same answer again.
        at = jax.lax.dynamic_slice_in_dim(places, first, block)
        r, p, c = jnp.unravel_index(jnp.minimum(at, size - 1), wanted.shape)
        clear = lines(grid, table, eyes[r, p], ends[r, c], None if taken is None else taken[r])
        return first + block, found.at[at].set(clear, mode="drop")

    start = (jnp.int32(0), jnp.zeros(size, bool))
    return jax.lax.while_loop(lambda s: s[0] < count, cast, start)[1].reshape(wanted.shape)


__all__ = ["BLOCK", "lines", "wanted_lines"]
