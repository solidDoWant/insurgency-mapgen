"""Numerically stable bounded and hybrid action distributions in pure JAX.

Provides a tanh-squashed diagonal Gaussian with exact Jacobian correction, a
diagonal Beta distribution with positive concentration clamping, independent
Bernoulli (sigmoid) heads, and a hybrid Tanh-Gaussian + Bernoulli distribution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp

_LOG_2 = math.log(2.0)
_LOG_2PI = math.log(2.0 * math.pi)
_DEFAULT_EPS = 1e-6
_BERNOULLI_ENTROPY_LOGIT_CLIP = 80.0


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


def bernoulli_log_prob(logits: jax.Array, action: jax.Array) -> jax.Array:
    """Exact independent Bernoulli log-probability summed along the trailing action axis.

    Accepts binary actions encoded as ``{0.0, 1.0}`` (thresholded at ``0.5``) and computes
    ``log_sigmoid(z)`` for active triggers and ``log_sigmoid(-z)`` for inactive triggers so
    values and gradients stay finite for arbitrarily large logits.
    """
    z = logits.astype(jnp.float32)
    active = action.astype(jnp.float32) > jnp.float32(0.5)
    per_dim = jnp.where(active, jax.nn.log_sigmoid(z), jax.nn.log_sigmoid(-z))
    return jnp.sum(per_dim, axis=-1)


def bernoulli_sample(key: jax.Array, logits: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Sample independent binary actions in ``{0.0, 1.0}`` and return ``(sample, log_prob)``."""
    z = logits.astype(jnp.float32)
    probs = jax.nn.sigmoid(z)
    sample = jax.random.bernoulli(key, probs).astype(jnp.float32)
    return sample, bernoulli_log_prob(z, sample)


def bernoulli_entropy(logits: jax.Array) -> jax.Array:
    """Exact independent Bernoulli entropy summed along the trailing action axis.

    Smooth and NaN-free across the entire float32 domain.
    """
    z = jnp.clip(
        logits.astype(jnp.float32),
        jnp.float32(-_BERNOULLI_ENTROPY_LOGIT_CLIP),
        jnp.float32(_BERNOULLI_ENTROPY_LOGIT_CLIP),
    )
    p = jax.nn.sigmoid(z)
    per_dim = -p * jax.nn.log_sigmoid(z) - (jnp.float32(1.0) - p) * jax.nn.log_sigmoid(-z)
    return jnp.sum(per_dim, axis=-1)


def bernoulli_mode(logits: jax.Array) -> jax.Array:
    """Deterministic Bernoulli mode ``(logits > 0.0)`` encoded in ``{0.0, 1.0}``."""
    return (logits.astype(jnp.float32) > jnp.float32(0.0)).astype(jnp.float32)


def _mask_categorical_logits(logits: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Mask invalid categorical logits to ``-1e9`` (NaN-free in softmax, entropy, and gradients)."""
    z = logits.astype(jnp.float32)
    if mask is None:
        return z
    return jnp.where(mask.astype(jnp.bool_), z, jnp.float32(-1e9))


def categorical_log_prob(
    logits: jax.Array,
    action: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Exact categorical log-probability for a one-hot (or argmax-encoded) action slice."""
    z = _mask_categorical_logits(logits, mask)
    idx = jnp.argmax(action.astype(jnp.float32), axis=-1)
    log_probs = jax.nn.log_softmax(z, axis=-1)
    return jnp.take_along_axis(log_probs, idx[..., None], axis=-1)[..., 0]


def categorical_sample(
    key: jax.Array,
    logits: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Sample a one-hot categorical action in ``{0.0, 1.0}^K`` and return ``(one_hot, log_prob)``."""
    z = _mask_categorical_logits(logits, mask)
    num_classes = int(z.shape[-1])
    idx = jax.random.categorical(key, z, axis=-1)
    one_hot = jax.nn.one_hot(idx, num_classes, dtype=jnp.float32)
    log_probs = jax.nn.log_softmax(z, axis=-1)
    lp = jnp.take_along_axis(log_probs, idx[..., None], axis=-1)[..., 0]
    return one_hot, lp


def categorical_entropy(
    logits: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Exact categorical entropy ``-sum(p * log p)`` along the trailing axis."""
    z = _mask_categorical_logits(logits, mask)
    log_probs = jax.nn.log_softmax(z, axis=-1)
    probs = jnp.exp(log_probs)
    if mask is not None:
        probs = jnp.where(mask.astype(jnp.bool_), probs, jnp.float32(0.0))
    return -jnp.sum(probs * log_probs, axis=-1)


def categorical_mode(
    logits: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Deterministic categorical mode as a one-hot vector in ``{0.0, 1.0}^K``."""
    z = _mask_categorical_logits(logits, mask)
    num_classes = int(z.shape[-1])
    idx = jnp.argmax(z, axis=-1)
    return jax.nn.one_hot(idx, num_classes, dtype=jnp.float32)


def _split_hybrid_indices(
    action_dim: int,
    binary_indices: Sequence[int],
    categorical_slices: Sequence[tuple[int, int]] = (),
) -> tuple[jax.Array, jax.Array]:
    """Return ``(cont_idx, bin_idx)`` int32 index arrays excluding binary and categorical channels."""
    bin_set = {int(i) for i in binary_indices}
    cat_set: set[int] = set()
    for start, end in categorical_slices:
        cat_set.update(range(int(start), int(end)))
    cont = [i for i in range(action_dim) if i not in bin_set and i not in cat_set]
    bins = sorted(bin_set)
    return jnp.asarray(cont, dtype=jnp.int32), jnp.asarray(bins, dtype=jnp.int32)


def hybrid_bernoulli_sample_with_raw(
    key: jax.Array,
    pi_raw: jax.Array,
    cont_log_std: jax.Array,
    binary_indices: Sequence[int],
    *,
    categorical_slices: Sequence[tuple[int, int]] = (),
    categorical_masks: Sequence[jax.Array | None] = (),
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample ``(action, raw_u, log_prob)`` from a hybrid Tanh-Gaussian + Bernoulli + Categorical policy.

    Continuous channels are sampled from a tanh-squashed diagonal Gaussian using ``cont_log_std``
    (shaped for continuous channels only). Binary channels in ``binary_indices`` are sampled from
    independent ``Bernoulli(logits=pi_raw[..., bin_idx])`` in ``{0.0, 1.0}``. Each ``(start, end)``
    slice in ``categorical_slices`` is sampled from a mutually-exclusive categorical distribution
    encoded as a one-hot vector in ``{0.0, 1.0}^{end - start}``.
    """
    action_dim = int(pi_raw.shape[-1])
    cont_idx, bin_idx = _split_hybrid_indices(action_dim, binary_indices, categorical_slices)
    num_keys = 2 + len(categorical_slices)
    keys = jax.random.split(key, num_keys)
    k_cont, k_bin = keys[0], keys[1]

    pi_f = pi_raw.astype(jnp.float32)
    action = jnp.zeros_like(pi_f)
    raw_u = jnp.zeros_like(pi_f)
    total_lp = jnp.zeros(pi_f.shape[:-1], dtype=jnp.float32)

    if int(cont_idx.shape[0]) > 0:
        cont_mean = jnp.take(pi_f, cont_idx, axis=-1)
        ls = jnp.broadcast_to(cont_log_std.astype(jnp.float32), cont_mean.shape)
        cont_act, cont_raw_u, cont_lp = tanh_gaussian_sample_with_raw(
            k_cont,
            cont_mean,
            ls,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
        )
        action = action.at[..., cont_idx].set(cont_act)
        raw_u = raw_u.at[..., cont_idx].set(cont_raw_u)
        total_lp = total_lp + cont_lp

    if int(bin_idx.shape[0]) > 0:
        bin_logits = jnp.take(pi_f, bin_idx, axis=-1)
        bin_act, bin_lp = bernoulli_sample(k_bin, bin_logits)
        action = action.at[..., bin_idx].set(bin_act)
        raw_u = raw_u.at[..., bin_idx].set(bin_act)
        total_lp = total_lp + bin_lp

    for i, (start, end) in enumerate(categorical_slices):
        c_mask = categorical_masks[i] if i < len(categorical_masks) else None
        cat_act, cat_lp = categorical_sample(keys[2 + i], pi_f[..., start:end], mask=c_mask)
        action = action.at[..., start:end].set(cat_act)
        raw_u = raw_u.at[..., start:end].set(cat_act)
        total_lp = total_lp + cat_lp

    return action, raw_u, total_lp


def hybrid_bernoulli_log_prob(
    pi_raw: jax.Array,
    cont_log_std: jax.Array,
    action: jax.Array,
    binary_indices: Sequence[int],
    *,
    categorical_slices: Sequence[tuple[int, int]] = (),
    categorical_masks: Sequence[jax.Array | None] = (),
    raw_action: jax.Array | None = None,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
    eps: float = _DEFAULT_EPS,
) -> jax.Array:
    """Exact hybrid log-probability summed across continuous, binary, and categorical heads."""
    action_dim = int(pi_raw.shape[-1])
    cont_idx, bin_idx = _split_hybrid_indices(action_dim, binary_indices, categorical_slices)

    pi_f = pi_raw.astype(jnp.float32)
    act_f = action.astype(jnp.float32)
    total_lp = jnp.zeros(pi_f.shape[:-1], dtype=jnp.float32)

    if int(cont_idx.shape[0]) > 0:
        cont_mean = jnp.take(pi_f, cont_idx, axis=-1)
        cont_act = jnp.take(act_f, cont_idx, axis=-1)
        cont_raw = None if raw_action is None else jnp.take(raw_action.astype(jnp.float32), cont_idx, axis=-1)
        ls = jnp.broadcast_to(cont_log_std.astype(jnp.float32), cont_mean.shape)
        total_lp = total_lp + tanh_gaussian_log_prob(
            cont_mean,
            ls,
            cont_act,
            raw_action=cont_raw,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            eps=eps,
        )

    if int(bin_idx.shape[0]) > 0:
        bin_logits = jnp.take(pi_f, bin_idx, axis=-1)
        bin_act = jnp.take(act_f, bin_idx, axis=-1)
        total_lp = total_lp + bernoulli_log_prob(bin_logits, bin_act)

    for i, (start, end) in enumerate(categorical_slices):
        c_mask = categorical_masks[i] if i < len(categorical_masks) else None
        total_lp = total_lp + categorical_log_prob(pi_f[..., start:end], act_f[..., start:end], mask=c_mask)

    return total_lp


def hybrid_bernoulli_entropy_from_raw(
    pi_raw: jax.Array,
    cont_log_std: jax.Array,
    action: jax.Array,
    binary_indices: Sequence[int],
    *,
    categorical_slices: Sequence[tuple[int, int]] = (),
    categorical_masks: Sequence[jax.Array | None] = (),
    raw_action: jax.Array | None = None,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
    eps: float = _DEFAULT_EPS,
) -> jax.Array:
    """Exact hybrid entropy summed across continuous, binary, and categorical heads."""
    action_dim = int(pi_raw.shape[-1])
    cont_idx, bin_idx = _split_hybrid_indices(action_dim, binary_indices, categorical_slices)

    pi_f = pi_raw.astype(jnp.float32)
    act_f = action.astype(jnp.float32)
    total_ent = jnp.zeros(pi_f.shape[:-1], dtype=jnp.float32)

    if int(cont_idx.shape[0]) > 0:
        cont_mean = jnp.take(pi_f, cont_idx, axis=-1)
        cont_act = jnp.take(act_f, cont_idx, axis=-1)
        cont_raw = None if raw_action is None else jnp.take(raw_action.astype(jnp.float32), cont_idx, axis=-1)
        ls = jnp.broadcast_to(cont_log_std.astype(jnp.float32), cont_mean.shape)
        total_ent = total_ent + tanh_gaussian_entropy_from_raw(
            cont_mean,
            ls,
            cont_act,
            raw_action=cont_raw,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            eps=eps,
        )

    if int(bin_idx.shape[0]) > 0:
        bin_logits = jnp.take(pi_f, bin_idx, axis=-1)
        total_ent = total_ent + bernoulli_entropy(bin_logits)

    for i, (start, end) in enumerate(categorical_slices):
        c_mask = categorical_masks[i] if i < len(categorical_masks) else None
        total_ent = total_ent + categorical_entropy(pi_f[..., start:end], mask=c_mask)

    return total_ent


def hybrid_bernoulli_mode(
    pi_raw: jax.Array,
    binary_indices: Sequence[int],
    *,
    categorical_slices: Sequence[tuple[int, int]] = (),
    categorical_masks: Sequence[jax.Array | None] = (),
) -> jax.Array:
    """Deterministic hybrid action: ``tanh(mean)`` continuous, ``(logit > 0)`` binary, ``one_hot(argmax)`` cat."""
    action_dim = int(pi_raw.shape[-1])
    cont_idx, bin_idx = _split_hybrid_indices(action_dim, binary_indices, categorical_slices)
    pi_f = pi_raw.astype(jnp.float32)
    out = jnp.zeros_like(pi_f)
    if int(cont_idx.shape[0]) > 0:
        out = out.at[..., cont_idx].set(tanh_gaussian_mode(jnp.take(pi_f, cont_idx, axis=-1)))
    if int(bin_idx.shape[0]) > 0:
        out = out.at[..., bin_idx].set(bernoulli_mode(jnp.take(pi_f, bin_idx, axis=-1)))
    for i, (start, end) in enumerate(categorical_slices):
        c_mask = categorical_masks[i] if i < len(categorical_masks) else None
        out = out.at[..., start:end].set(categorical_mode(pi_f[..., start:end], mask=c_mask))
    return out
