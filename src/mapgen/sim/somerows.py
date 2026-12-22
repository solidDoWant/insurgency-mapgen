"""A costly function of a few rows of a batch.

Inside a `jax.vmap` every row pays for the most expensive path. `for_some` wraps a function that only some rows need:
its rule for `jax.vmap` collects those rows and runs the function for them alone. The result is the same as with a run
for every row."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp

# The rows of the small run are this part of the batch. When more need it, every row runs.
PART: Final = 8


def for_some(function: Callable[..., Any], other: float) -> Callable[..., Any]:
    """`function(*row, shared)` where `needed` is true and `other` elsewhere, called as `result(needed, row, shared)`.

    `row` is a tuple of arrays that a batch may map, and `shared` holds what is the same for the whole batch.
    `function` gives one number, or an array of one shape for every row."""

    @jax.custom_batching.custom_vmap
    def batch(needed: Any, row: Any, shared: Any) -> Any:
        """`chosen` for a batch: `needed` and each of `row` have a leading axis."""
        size = needed.shape[0]
        most = max(size // PART, 1)

        def run(part: Any) -> Any:
            return jax.vmap(lambda r: function(*r, shared))(part)

        def few() -> Any:
            at = jnp.nonzero(needed, size=most, fill_value=size)[0]
            found = run(jax.tree.map(lambda a: a[jnp.minimum(at, size - 1)], row))
            return jnp.full((size, *found.shape[1:]), other, found.dtype).at[at].set(found, mode="drop")

        def every() -> Any:
            found = run(row)
            mask = needed.reshape(size, *(1,) * (found.ndim - 1))
            return jnp.where(mask, found, jnp.asarray(other, found.dtype))

        return jax.lax.cond(jnp.sum(needed) <= most, few, every)

    def spread(size: int, mapped: Any, needed: Any, row: Any, shared: Any) -> tuple[Any, Any]:
        """`needed` and `row` with the mapped axis on all of them."""
        if any(jax.tree.leaves(mapped[2])):
            raise ValueError("`shared` is the same for the whole batch")
        needed = needed if mapped[0] else jnp.broadcast_to(needed, (size, *jnp.shape(needed)))
        row = jax.tree.map(lambda a, m: a if m else jnp.broadcast_to(a, (size, *jnp.shape(a))), row, mapped[1])
        return needed, row

    @batch.def_vmap
    def batches(size: int, mapped: Any, needed: Any, row: Any, shared: Any) -> tuple[Any, bool]:
        # A batch of batches (the bots of many rounds) is one batch. A condition for each of them would run both sides.
        needed, row = spread(size, mapped, needed, row, shared)
        rows = needed.shape[1]
        flat = jax.tree.map(lambda a: a.reshape(size * rows, *a.shape[2:]), (needed, row))
        found = batch(*flat, shared)
        return found.reshape(size, rows, *found.shape[1:]), True

    @jax.custom_batching.custom_vmap
    def chosen(needed: Any, row: Any, shared: Any) -> Any:
        return jnp.where(needed, function(*row, shared), other)

    @chosen.def_vmap
    def batched(size: int, mapped: Any, needed: Any, row: Any, shared: Any) -> tuple[Any, bool]:
        return batch(*spread(size, mapped, needed, row, shared), shared), True

    return chosen


__all__ = ["PART", "for_some"]
