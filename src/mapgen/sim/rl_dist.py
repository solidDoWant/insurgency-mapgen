"""Numerically stable bounded action distributions in pure JAX.

Provides a tanh-squashed diagonal Gaussian with exact Jacobian correction and a
diagonal Beta distribution with positive concentration clamping.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

_LOG_2 = math.log(2.0)
_LOG_2PI = math.log(2.0 * math.pi)
_DEFAULT_EPS = 1e-6


def _safe_atanh(action: jax.Array, eps: float = _DEFAULT_EPS) -> jax.Array:
    """Compute arctanh on actions clamped strictly inside `(-1, 1)`."""
    clipped = jnp.clip(action.astype(jnp.float32), -1.0 + eps, 1.0 - eps)
    return jnp.arctanh(clipped)


def _tanh_log_prob_from_raw(
    mean: jax.Array,
    clamped_log_std: jax.Array,
    raw_u: jax.Array,
) -> jax.Array:
    """Log density of `tanh(u)` for `u ~ N(mean, exp(clamped_log_std)^2)`."""
    mean_f = mean.astype(jnp.float32)
    log_std_f = clamped_log_std.astype(jnp.float32)
    u = raw_u.astype(jnp.float32)
    inv_std = jnp.exp(-log_std_f)
    z = (u - mean_f) * inv_std
    gauss_lp = -0.5 * (jnp.square(z) + 2.0 * log_std_f + _LOG_2PI)
    log_abs_det_jac = 2.0 * (_LOG_2 - u - jax.nn.softplus(-2.0 * u))
    return jnp.sum(gauss_lp - log_abs_det_jac, axis=-1)


def tanh_gaussian_sample_with_raw(
    key: jax.Array,
    mean: jax.Array,
    log_std: jax.Array,
    *,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample ``(action, raw_u, log_prob)`` from a tanh-squashed diagonal Gaussian."""
    clamped_log_std = jnp.clip(log_std.astype(jnp.float32), log_std_min, log_std_max)
    std = jnp.exp(clamped_log_std)
    noise = jax.random.normal(key, mean.shape, dtype=jnp.float32)
    raw_u = mean.astype(jnp.float32) + std * noise
    action = jnp.tanh(raw_u)
    log_prob = _tanh_log_prob_from_raw(mean, clamped_log_std, raw_u)
    return action, raw_u, log_prob


def tanh_gaussian_sample(
    key: jax.Array,
    mean: jax.Array,
    log_std: jax.Array,
    *,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
) -> tuple[jax.Array, jax.Array]:
    """Sample ``(action, log_prob)`` from a tanh-squashed diagonal Gaussian."""
    action, _, log_prob = tanh_gaussian_sample_with_raw(
        key,
        mean,
        log_std,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
    )
    return action, log_prob


def tanh_gaussian_log_prob(
    mean: jax.Array,
    log_std: jax.Array,
    action: jax.Array,
    *,
    raw_action: jax.Array | None = None,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
    eps: float = _DEFAULT_EPS,
) -> jax.Array:
    """Exact tanh-squashed Gaussian log-probability with stable Jacobian correction.

    When `raw_action` (the pre-tanh sample `u`) is omitted, `u` is recovered via
    clamped `atanh(clip(action, -1 + eps, 1 - eps))` so values and gradients
    remain finite even when `action` saturates at `±1`.
    """
    clamped_log_std = jnp.clip(log_std.astype(jnp.float32), log_std_min, log_std_max)
    u = _safe_atanh(action, eps=eps) if raw_action is None else raw_action.astype(jnp.float32)
    return _tanh_log_prob_from_raw(mean, clamped_log_std, u)


def tanh_gaussian_mode(mean: jax.Array) -> jax.Array:
    """Deterministic mode proxy `tanh(mean)` for evaluation rollouts."""
    return jnp.tanh(mean.astype(jnp.float32))


def tanh_gaussian_entropy_proxy(
    mean: jax.Array,
    log_std: jax.Array,
    *,
    key: jax.Array | None = None,
    num_samples: int = 1,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
) -> jax.Array:
    """Entropy proxy for a tanh-squashed diagonal Gaussian.

    If `key` is `None`, returns the closed-form pre-tanh Gaussian entropy upper
    bound. If `key` is provided, returns a Monte Carlo estimate of the exact
    differential entropy using `num_samples` draws.
    """
    clamped_log_std = jnp.clip(log_std.astype(jnp.float32), log_std_min, log_std_max)
    if key is None:
        return jnp.sum(0.5 * (1.0 + _LOG_2PI) + clamped_log_std, axis=-1)

    if num_samples < 1:
        msg = f"num_samples must be >= 1, got {num_samples}"
        raise ValueError(msg)
    keys = jax.random.split(key, num_samples)

    def _one_sample(subkey: jax.Array) -> jax.Array:
        _, lp = tanh_gaussian_sample(
            subkey,
            mean,
            clamped_log_std,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
        )
        return -lp

    return jnp.mean(jax.vmap(_one_sample)(keys), axis=0)


def tanh_gaussian_entropy_from_raw(
    mean: jax.Array,
    log_std: jax.Array,
    action: jax.Array,
    *,
    raw_action: jax.Array | None = None,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
    eps: float = _DEFAULT_EPS,
) -> jax.Array:
    """Jacobian-corrected differential entropy estimate for a tanh-squashed Gaussian.

    Computes ``H(U) + log |det d tanh(u_rep) / du|`` using a reparameterized pre-tanh
    sample ``u_rep = mean + std * stop_gradient((u - mean) / std)`` so gradients with
    respect to ``mean`` and ``log_std`` flow through the tanh Jacobian term, preventing
    unbounded ``log_std`` growth and bimodal action saturation.
    """
    mean_f = mean.astype(jnp.float32)
    clamped_log_std = jnp.clip(log_std.astype(jnp.float32), log_std_min, log_std_max)
    std = jnp.exp(clamped_log_std)
    u = _safe_atanh(action, eps=eps) if raw_action is None else raw_action.astype(jnp.float32)
    z_const = jax.lax.stop_gradient((u - mean_f) * jnp.exp(-clamped_log_std))
    u_rep = mean_f + std * z_const
    gauss_ent = 0.5 * (1.0 + _LOG_2PI) + clamped_log_std
    log_abs_det_jac = 2.0 * (_LOG_2 - u_rep - jax.nn.softplus(-2.0 * u_rep))
    return jnp.sum(gauss_ent + log_abs_det_jac, axis=-1)


def _clamp_concentrations(
    alpha: jax.Array,
    beta: jax.Array,
    *,
    min_concentration: float,
    max_concentration: float,
) -> tuple[jax.Array, jax.Array]:
    a = jnp.clip(alpha.astype(jnp.float32), min_concentration, max_concentration)
    b = jnp.clip(beta.astype(jnp.float32), min_concentration, max_concentration)
    return a, b


def beta_sample(
    key: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    *,
    min_concentration: float = 1.0,
    max_concentration: float = 1e4,
    eps: float = _DEFAULT_EPS,
) -> jax.Array:
    """Sample bounded actions in `(0, 1)` from a diagonal Beta distribution."""
    a, b = _clamp_concentrations(alpha, beta, min_concentration=min_concentration, max_concentration=max_concentration)
    sample = jax.random.beta(key, a, b)
    return jnp.clip(sample.astype(jnp.float32), eps, 1.0 - eps)


def beta_log_prob(
    alpha: jax.Array,
    beta: jax.Array,
    x: jax.Array,
    *,
    min_concentration: float = 1.0,
    max_concentration: float = 1e4,
    eps: float = _DEFAULT_EPS,
) -> jax.Array:
    """Diagonal Beta log-probability summed along the trailing action axis."""
    a, b = _clamp_concentrations(alpha, beta, min_concentration=min_concentration, max_concentration=max_concentration)
    xc = jnp.clip(x.astype(jnp.float32), eps, 1.0 - eps)
    log_norm = jax.lax.lgamma(a) + jax.lax.lgamma(b) - jax.lax.lgamma(a + b)
    log_pdf = (a - 1.0) * jnp.log(xc) + (b - 1.0) * jnp.log1p(-xc) - log_norm
    return jnp.sum(log_pdf, axis=-1)


def beta_mode(
    alpha: jax.Array,
    beta: jax.Array,
    *,
    min_concentration: float = 1.0,
    max_concentration: float = 1e4,
) -> jax.Array:
    """Mode of a Beta distribution (falls back to mean when non-unimodal)."""
    a, b = _clamp_concentrations(alpha, beta, min_concentration=min_concentration, max_concentration=max_concentration)
    both_gt_one = (a > 1.0) & (b > 1.0)
    safe_denom = jnp.where(both_gt_one, a + b - 2.0, 1.0)
    interior_mode = (a - 1.0) / safe_denom
    mean = a / (a + b)
    mode = jnp.where(both_gt_one, interior_mode, mean)
    mode = jnp.where((a == 1.0) & (b > 1.0), 0.0, mode)
    mode = jnp.where((a > 1.0) & (b == 1.0), 1.0, mode)
    return jnp.where((a == 1.0) & (b == 1.0), 0.5, mode)
