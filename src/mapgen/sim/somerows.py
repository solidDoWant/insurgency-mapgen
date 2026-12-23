"""A costly function of a few rows of a batch.

Inside a `jax.vmap` every row pays for the most expensive path. `for_some` wraps a function that only some rows need:
its rule for `jax.vmap` collects those rows and runs the function for them alone. The result is the same as with a run
for every row."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp

# The rows that run at a time are this part of the batch.
PART: Final = 8


def for_some(function: Callable[..., Any], other: float) -> Callable[..., Any]:
    """`function(*row, shared)` where `needed` is true and `other` elsewhere, called as `result(needed, row, shared)`.

    `row` is a tuple of arrays that a batch may map, and `shared` holds what is the same for the whole batch. A batch of
    such batches may have a `shared` for each of them.
    `function` gives one number, or an array of one shape for every row."""

    @jax.custom_batching.custom_vmap
    def batch(needed: Any, row: Any, shared: Any) -> Any:
        """`chosen` for a batch: `needed` and each of `row` have a leading axis. The rows that need it run a part of the
        batch at a time, so a batch that all needs it takes no more memory than its part, and one that none needs runs
        nothing."""
        size = needed.shape[0]
        most = max(size // PART, 1)
        at = jnp.nonzero(needed, size=-(-size // most) * most, fill_value=size)[0]
        count = jnp.sum(needed)

        def one(r: Any) -> Any:
            return function(*r, shared)

        def play(state: tuple[Any, Any]) -> tuple[Any, Any]:
            first, result = state
            return first + most, some(at, first, most, row, shared, result)

        like = jax.eval_shape(one, jax.tree.map(lambda a: a[0], row))
        start = jnp.zeros((), at.dtype), jnp.full((size, *like.shape), other, like.dtype)
        return jax.lax.while_loop(lambda state: state[0] < count, play, start)[1]

    def some(at: Any, first: Any, most: int, row: Any, shared: Any, result: Any) -> Any:  # noqa: PLR0917
        """`result` with the function of the `most` rows that `at` names from `first` on."""
        rows = jax.lax.dynamic_slice(at, (first,), (most,))
        parts = jax.tree.map(lambda a: a[jnp.minimum(rows, result.shape[0] - 1)], row)
        return result.at[rows].set(jax.vmap(lambda r: function(*r, shared))(parts), mode="drop")

    def side_by_side(needed: Any, row: Any, shared: Any, own: Any) -> Any:
        """`batch` for several batches (the first axis) that each have those leaves of `shared` that `own` marks. They
        take their parts at the same time, until the one with the most rows is through."""
        size = needed.shape[1]
        most = max(size // PART, 1)
        at = jax.vmap(lambda n: jnp.nonzero(n, size=-(-size // most) * most, fill_value=size)[0])(needed)
        count = jnp.sum(needed, axis=1).max()
        first_shared = jax.tree.map(lambda a, m: a[0] if m else a, shared, own)
        like = jax.eval_shape(lambda r: function(*r, first_shared), jax.tree.map(lambda a: a[0, 0], row))
        axes = jax.tree.map(lambda m: 0 if m else None, own)
        play = jax.vmap(some, in_axes=(0, None, None, 0, axes, 0))
        start = jnp.zeros((), at.dtype), jnp.full((*needed.shape, *like.shape), other, like.dtype)
        return jax.lax.while_loop(
            lambda state: state[0] < count,
            lambda state: (state[0] + most, play(at, state[0], most, row, shared, state[1])),
            start,
        )[1]

    def spread(size: int, mapped: Any, needed: Any, row: Any) -> tuple[Any, Any]:
        """`needed` and `row` with the mapped axis on all of them."""
        needed = needed if mapped[0] else jnp.broadcast_to(needed, (size, *jnp.shape(needed)))
        row = jax.tree.map(lambda a, m: a if m else jnp.broadcast_to(a, (size, *jnp.shape(a))), row, mapped[1])
        return needed, row

    @batch.def_vmap
    def batches(size: int, mapped: Any, needed: Any, row: Any, shared: Any) -> tuple[Any, bool]:
        # A batch of batches (the bots of many rounds) is one batch. A condition for each of them would run both sides.
        needed, row = spread(size, mapped, needed, row)
        if any(jax.tree.leaves(mapped[2])):
            return side_by_side(needed, row, shared, mapped[2]), True
        rows = needed.shape[1]
        flat = jax.tree.map(lambda a: a.reshape(size * rows, *a.shape[2:]), (needed, row))
        found = batch(*flat, shared)
        return found.reshape(size, rows, *found.shape[1:]), True

    @jax.custom_batching.custom_vmap
    def chosen(needed: Any, row: Any, shared: Any) -> Any:
        return jnp.where(needed, function(*row, shared), other)

    @chosen.def_vmap
    def batched(size: int, mapped: Any, needed: Any, row: Any, shared: Any) -> tuple[Any, bool]:
        if any(jax.tree.leaves(mapped[2])):
            raise ValueError("`shared` is the same for the whole batch")
        return batch(*spread(size, mapped, needed, row), shared), True

    return chosen


__all__ = ["PART", "for_some"]
