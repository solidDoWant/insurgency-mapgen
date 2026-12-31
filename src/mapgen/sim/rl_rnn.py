"""Recurrent GRU primitives with strict reset masking and chunked shuffling."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp


def _zero_done_carry(carry: jax.Array, prev_done: jax.Array) -> jax.Array:
    """Zero hidden state rows where `prev_done` is True (safe even against NaN carry)."""
    done_mask = prev_done.astype(jnp.bool_)
    while done_mask.ndim < carry.ndim:
        done_mask = done_mask[..., None]
    return jnp.where(done_mask, jnp.zeros_like(carry), carry)


def init_gru_carry(
    batch_size: int,
    hidden_size: int,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> jax.Array:
    """Allocate a zero-initialized GRU hidden state of shape `(batch_size, hidden_size)`."""
    return jnp.zeros((batch_size, hidden_size), dtype=dtype)


class GRUCellBlock(nn.Module):
    """Single-step Flax Linen GRU block that zeroes carry when `prev_done` is True."""

    hidden_size: int

    @nn.compact
    def __call__(
        self,
        carry: jax.Array,
        inputs: jax.Array,
        prev_done: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        masked_carry = _zero_done_carry(carry, prev_done)
        carry_dtype = masked_carry.dtype
        cell_dtype = inputs.dtype
        cell = nn.GRUCell(features=self.hidden_size, dtype=cell_dtype)
        new_carry, output = cell(masked_carry.astype(cell_dtype), inputs)
        return new_carry.astype(carry_dtype), output


def gru_scan(
    apply_fn: Callable[[Any, jax.Array, jax.Array, jax.Array], Any],
    params: Any,
    carry: jax.Array,
    inputs: jax.Array,
    prev_done: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Scan a recurrent cell over `(T, B, ...)` sequences with strict reset masking.

    Whenever `prev_done[t, b]` is True, hidden state `carry[b]` is zeroed before
    processing `inputs[t, b]` so zero memory leaks across episode boundaries.
    """

    def _step(c: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        x_t, done_t = xs
        c_reset = _zero_done_carry(c, done_t)
        new_c, out_t = apply_fn(params, c_reset, x_t, done_t)
        return new_c, out_t

    final_carry, outputs = jax.lax.scan(_step, carry, (inputs, prev_done))
    return final_carry, outputs


def shuffle_trajectory_chunks[T](
    key: jax.Array,
    batch: T,
    *,
    chunk_len: int,
    num_minibatches: int,
) -> T:
    """Split `(T, B, ...)` into `(num_mb, chunk_len, B_mb, ...)` shuffled chunks.

    Preserves temporal order strictly within each chunk of length `chunk_len`
    while shuffling uniformly across both time chunks and batch environments.
    """
    leaves = jax.tree.leaves(batch)
    if not leaves:
        return batch

    t_len = int(leaves[0].shape[0])
    b_size = int(leaves[0].shape[1])
    if chunk_len < 1 or t_len % chunk_len != 0:
        msg = f"Time dimension ({t_len}) must be divisible by chunk_len ({chunk_len})"
        raise ValueError(msg)

    num_t_chunks = t_len // chunk_len
    total_chunks = num_t_chunks * b_size
    if num_minibatches < 1 or total_chunks % num_minibatches != 0:
        msg = f"total_chunks ({total_chunks}) must be divisible by num_minibatches ({num_minibatches})"
        raise ValueError(msg)

    mb_batch = total_chunks // num_minibatches
    perm = jax.random.permutation(key, total_chunks)

    def _chunk_and_shuffle(leaf: jax.Array) -> jax.Array:
        if leaf.shape[:2] != (t_len, b_size):
            msg = f"All leaves must share leading shape ({t_len}, {b_size}), got {leaf.shape[:2]}"
            raise ValueError(msg)
        rest = leaf.shape[2:]
        trailing_axes = tuple(range(3, leaf.ndim + 1))
        # (T, B, *rest) -> (num_t_chunks, chunk_len, B, *rest) -> (num_t_chunks, B, chunk_len, *rest)
        x = leaf.reshape((num_t_chunks, chunk_len, b_size, *rest))
        x = jnp.transpose(x, (0, 2, 1, *trailing_axes))
        x = x.reshape((total_chunks, chunk_len, *rest))[perm]
        # (num_minibatches, mb_batch, chunk_len, *rest) -> (num_minibatches, chunk_len, mb_batch, *rest)
        x = x.reshape((num_minibatches, mb_batch, chunk_len, *rest))
        return jnp.transpose(x, (0, 2, 1, *trailing_axes))

    return jax.tree.map(_chunk_and_shuffle, batch)
