"""Pure-JAX normalization, symlog/two-hot scaling, and PopArt value rescaling.

All running statistics are accumulated in float32 using Chan's parallel batch
variance update to avoid catastrophic cancellation and keep updates numerically
stable under vectorized rollouts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

type ObsMinStd = float | tuple[float, ...]

DEFAULT_OBS_MIN_STD: Final[float] = 0.1


class RunningStats(NamedTuple):
    """Running mean, variance, and sample count (all float32)."""

    mean: jax.Array
    var: jax.Array
    count: jax.Array


class PopArtState(NamedTuple):
    """Running target statistics for PopArt adaptive value rescaling (all float32)."""

    mean: jax.Array
    var: jax.Array
    count: jax.Array


def init_running_stats(shape: tuple[int, ...] = (), *, initial_count: float = 0.0) -> RunningStats:
    """Create initial running statistics for observations of trailing shape `shape`."""
    return RunningStats(
        mean=jnp.zeros(shape, dtype=jnp.float32),
        var=jnp.ones(shape, dtype=jnp.float32),
        count=jnp.asarray(initial_count, dtype=jnp.float32),
    )


def _batch_moments(
    x_f32: jax.Array,
    batch_ndim: int,
    stats_ndim: int,
    mask: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(batch_mean, batch_var, batch_count)`` over leading ``batch_ndim`` axes."""
    batch_axes = tuple(range(batch_ndim))
    if mask is None:
        n_int = 1
        for dim in x_f32.shape[:batch_ndim]:
            n_int *= dim
        batch_count = jnp.asarray(float(n_int), dtype=jnp.float32)
        return jnp.mean(x_f32, axis=batch_axes), jnp.var(x_f32, axis=batch_axes), batch_count
    m = mask.astype(jnp.float32)
    if m.shape != x_f32.shape[:batch_ndim]:
        msg = f"Mask shape {m.shape} does not match batch shape {x_f32.shape[:batch_ndim]}"
        raise ValueError(msg)
    m_b = m.reshape((*m.shape, *(1,) * stats_ndim))
    batch_count = jnp.sum(m)
    safe_count = jnp.maximum(batch_count, jnp.float32(1.0))
    batch_mean = jnp.sum(x_f32 * m_b, axis=batch_axes) / safe_count
    batch_var = jnp.sum(jnp.square(x_f32 - batch_mean) * m_b, axis=batch_axes) / safe_count
    return batch_mean, batch_var, batch_count


def _parallel_moments_update(
    mean: jax.Array,
    var: jax.Array,
    count: jax.Array,
    x: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Merge a batch `x` into `(mean, var, count)` using Chan's parallel formula."""
    x_f32 = x.astype(jnp.float32)
    batch_ndim = x_f32.ndim - mean.ndim
    if batch_ndim < 0:
        msg = f"Input rank {x_f32.ndim} is smaller than stats rank {mean.ndim}"
        raise ValueError(msg)
    if x_f32.shape[batch_ndim:] != mean.shape:
        msg = f"Input trailing shape {x_f32.shape[batch_ndim:]} does not match stats shape {mean.shape}"
        raise ValueError(msg)

    n_int = 1
    for dim in x_f32.shape[:batch_ndim]:
        n_int *= dim
    if n_int == 0:
        return mean, var, count

    batch_mean, batch_var, batch_count = _batch_moments(x_f32, batch_ndim, mean.ndim, mask)

    delta = batch_mean - mean
    total_count = count + batch_count
    safe_total = jnp.maximum(total_count, 1.0)

    cand_mean = jnp.where(count == 0.0, batch_mean, mean + delta * (batch_count / safe_total))
    m_a = var * count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + jnp.square(delta) * (count * batch_count / safe_total)
    cand_var = jnp.maximum(jnp.where(count == 0.0, batch_var, m2 / safe_total), 0.0)
    if mask is None:
        return cand_mean, cand_var, total_count
    has_valid = batch_count > 0.0
    return (
        jnp.where(has_valid, cand_mean, mean),
        jnp.where(has_valid, cand_var, var),
        jnp.where(has_valid, total_count, count),
    )


def update_running_stats(
    stats: RunningStats,
    batch: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> RunningStats:
    """Update `stats` with a new batch using Chan's parallel Welford update in float32."""
    new_mean, new_var, new_count = _parallel_moments_update(
        stats.mean,
        stats.var,
        stats.count,
        batch,
        mask=mask,
    )
    return RunningStats(mean=new_mean, var=new_var, count=new_count)


def _resolve_min_std_array(
    min_std: float | jax.Array | Sequence[float],
    target_shape: tuple[int, ...],
) -> jax.Array:
    """Convert scalar or per-channel ``min_std`` to a float32 array broadcastable to ``target_shape``."""
    if isinstance(min_std, jax.Array):
        arr = min_std.astype(jnp.float32)
    elif isinstance(min_std, Sequence):
        arr = jnp.asarray(min_std, dtype=jnp.float32)
    else:
        return jnp.float32(min_std)
    if arr.ndim == 0:
        return arr
    if target_shape and arr.ndim == 1:
        target_dim = target_shape[-1]
        cur_dim = int(arr.shape[0])
        if cur_dim < target_dim:
            arr = jnp.pad(arr, (0, target_dim - cur_dim), constant_values=jnp.float32(0.0))
        elif cur_dim > target_dim:
            arr = arr[:target_dim]
    return arr


def validate_obs_min_std(value: ObsMinStd) -> None:
    """Validate that scalar or per-channel ``obs_min_std`` values are finite and non-negative."""
    if isinstance(value, tuple):
        if not all(not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0 for v in value):
            raise ValueError("obs_min_std entries must all be finite and >= 0.0")
        return
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"obs_min_std must be finite and >= 0.0, got {value}")


def normalize_obs(
    obs: jax.Array,
    stats: RunningStats,
    *,
    clip: float = 10.0,
    eps: float = 1e-8,
    min_std: float | jax.Array | Sequence[float] = 0.0,
) -> jax.Array:
    """Standardize `obs` using `stats` and clip symmetrically to `[-clip, clip]`."""
    min_std_arr = _resolve_min_std_array(min_std, stats.var.shape)
    std = jnp.maximum(jnp.sqrt(jnp.maximum(stats.var, 0.0) + eps), min_std_arr)
    normed = (obs.astype(jnp.float32) - stats.mean) / std
    return jnp.clip(normed, -clip, clip)


def _sanitize_nonneg_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    val = float(value)
    return max(0.0, val) if math.isfinite(val) else 0.0


def obs_min_std_from_meta(meta: Mapping[str, Any] | None) -> ObsMinStd:
    """Extract ``obs_min_std`` from checkpoint ``meta``, ``meta['extra_meta']``, or ``meta['config']``.

    Returns ``0.0`` when absent or ``None`` so older checkpoints preserve legacy normalization.
    Supports both scalar floats and per-channel float lists/tuples.
    """
    if not isinstance(meta, Mapping):
        return 0.0
    raw: Any = meta.get("obs_min_std")
    for section in ("extra_meta", "config"):
        if raw is None and isinstance((sub := meta.get(section)), Mapping):
            raw = sub.get("obs_min_std")
    if isinstance(raw, list | tuple):
        return tuple(_sanitize_nonneg_float(item) for item in raw) if raw else 0.0
    return _sanitize_nonneg_float(raw)


def symlog(x: jax.Array) -> jax.Array:
    """Symmetric logarithm compression: `sign(x) * log1p(|x|)`."""
    xf = x.astype(jnp.float32)
    return jnp.sign(xf) * jnp.log1p(jnp.abs(xf))


def symexp(x: jax.Array) -> jax.Array:
    """Inverse of `symlog`: `sign(x) * expm1(|x|)`."""
    xf = x.astype(jnp.float32)
    return jnp.sign(xf) * jnp.expm1(jnp.abs(xf))


def twohot_encode(
    x: jax.Array,
    *,
    num_bins: int = 255,
    low: float = -20.0,
    high: float = 20.0,
    use_symlog: bool = True,
) -> jax.Array:
    """Encode scalar targets as a two-hot distribution over evenly spaced bins."""
    if num_bins < 2:
        msg = f"num_bins must be >= 2, got {num_bins}"
        raise ValueError(msg)
    if high <= low:
        msg = f"high ({high}) must be strictly greater than low ({low})"
        raise ValueError(msg)

    y = symlog(x) if use_symlog else x.astype(jnp.float32)
    y_clipped = jnp.clip(y, low, high)
    pos = (y_clipped - low) / (high - low) * float(num_bins - 1)
    k = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, num_bins - 2)
    weight_upper = pos - k.astype(jnp.float32)
    weight_lower = 1.0 - weight_upper

    oh_lower = jax.nn.one_hot(k, num_bins, dtype=jnp.float32)
    oh_upper = jax.nn.one_hot(k + 1, num_bins, dtype=jnp.float32)
    return oh_lower * weight_lower[..., None] + oh_upper * weight_upper[..., None]


def twohot_decode(
    probs_or_logits: jax.Array,
    *,
    low: float = -20.0,
    high: float = 20.0,
    from_logits: bool = False,
    use_symlog: bool = True,
) -> jax.Array:
    """Decode bin probabilities (or logits) back to scalar values via expectation."""
    num_bins = probs_or_logits.shape[-1]
    if num_bins < 2:
        msg = f"Last dimension must be >= 2, got {num_bins}"
        raise ValueError(msg)
    if high <= low:
        msg = f"high ({high}) must be strictly greater than low ({low})"
        raise ValueError(msg)

    probs = (
        jax.nn.softmax(probs_or_logits.astype(jnp.float32), axis=-1)
        if from_logits
        else probs_or_logits.astype(jnp.float32)
    )
    bins = jnp.linspace(low, high, num_bins, dtype=jnp.float32)
    expected = jnp.sum(probs * bins, axis=-1)
    return symexp(expected) if use_symlog else expected


def init_popart(shape: tuple[int, ...] = (), *, initial_count: float = 0.0) -> PopArtState:
    """Create initial PopArt statistics for scalar `()` or multi-head `(H,)` value heads."""
    return PopArtState(
        mean=jnp.zeros(shape, dtype=jnp.float32),
        var=jnp.ones(shape, dtype=jnp.float32),
        count=jnp.asarray(initial_count, dtype=jnp.float32),
    )


def popart_std(state: PopArtState, *, min_std: float = 1e-4, max_std: float = 1e6) -> jax.Array:
    """Return clamped float32 standard deviation for `state`."""
    return jnp.clip(jnp.sqrt(jnp.maximum(state.var, 0.0)), min_std, max_std)


def popart_normalize(
    targets: jax.Array,
    state: PopArtState,
    *,
    min_std: float = 1e-4,
    max_std: float = 1e6,
) -> jax.Array:
    """Normalize unscaled value targets using current PopArt statistics."""
    std = popart_std(state, min_std=min_std, max_std=max_std)
    return (targets.astype(jnp.float32) - state.mean) / std


def popart_denormalize(
    norm_values: jax.Array,
    state: PopArtState,
    *,
    min_std: float = 1e-4,
    max_std: float = 1e6,
) -> jax.Array:
    """Map normalized value-head predictions back to the unnormalized target scale."""
    std = popart_std(state, min_std=min_std, max_std=max_std)
    return norm_values.astype(jnp.float32) * std + state.mean


def popart_update(
    state: PopArtState,
    kernel: jax.Array,
    bias: jax.Array,
    targets: jax.Array,
    *,
    beta: float | None = None,
    min_std: float = 1e-4,
    max_std: float = 1e6,
    mask: jax.Array | None = None,
) -> tuple[PopArtState, jax.Array, jax.Array]:
    """Update PopArt statistics and rescale `(kernel, bias)` to preserve outputs.

    The linear head `x @ kernel + bias` is rescaled so that unnormalized
    predictions `popart_denormalize(x @ kernel_new + bias_new, state_new)` match
    `popart_denormalize(x @ kernel_old + bias_old, state_old)` identically up to
    floating-point rounding.
    """
    old_mean = state.mean
    old_std = popart_std(state, min_std=min_std, max_std=max_std)

    if beta is None:
        new_mean, new_var, new_count = _parallel_moments_update(
            state.mean,
            state.var,
            state.count,
            targets,
            mask=mask,
        )
    else:
        targets_f32 = targets.astype(jnp.float32)
        batch_ndim = targets_f32.ndim - state.mean.ndim
        if batch_ndim < 0:
            msg = f"Target rank {targets_f32.ndim} is smaller than stats rank {state.mean.ndim}"
            raise ValueError(msg)
        batch_mean, batch_var, batch_count = _batch_moments(targets_f32, batch_ndim, state.mean.ndim, mask)
        b = jnp.asarray(beta, dtype=jnp.float32)
        # First update replaces unit-variance placeholder when count is zero.
        ema_mean = (1.0 - b) * state.mean + b * batch_mean
        ema_var = (1.0 - b) * state.var + b * batch_var + b * (1.0 - b) * jnp.square(batch_mean - state.mean)
        cand_mean = jnp.where(state.count == 0.0, batch_mean, ema_mean)
        cand_var = jnp.where(state.count == 0.0, batch_var, jnp.maximum(ema_var, 0.0))
        cand_count = state.count + batch_count
        if mask is None:
            new_mean, new_var, new_count = cand_mean, cand_var, cand_count
        else:
            has_valid = batch_count > 0.0
            new_mean = jnp.where(has_valid, cand_mean, state.mean)
            new_var = jnp.where(has_valid, cand_var, state.var)
            new_count = jnp.where(has_valid, cand_count, state.count)

    new_state = PopArtState(mean=new_mean, var=new_var, count=new_count)
    new_std = popart_std(new_state, min_std=min_std, max_std=max_std)

    scale = old_std / new_std
    new_kernel = (kernel.astype(jnp.float32) * scale).astype(kernel.dtype)
    new_bias = ((old_std * bias.astype(jnp.float32) + old_mean - new_mean) / new_std).astype(bias.dtype)
    return new_state, new_kernel, new_bias
