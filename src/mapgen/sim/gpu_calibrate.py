"""Pure-JAX batched GPU calibration optimizer and empirical Wasserstein losses.

Provides smooth box bounds, full-covariance CMA-ES and separable CMA-ES as pure
JAX PyTree state transitions, a single-``jit`` ``lax.scan`` driver for zero
host-device syncs, and vectorized 1D / 2D sliced Wasserstein-1 distances.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

EIG_FLOOR: Final = 1e-12
SIGMA_MIN: Final = 1e-12
SIGMA_MAX: Final = 10.0


def _reflect_unit(u: jax.Array) -> jax.Array:
    """Fold unconstrained coordinates smoothly into ``[0, 1]`` with identity on the interior."""
    period = jnp.mod(u, 2.0)
    return jnp.where(period <= 1.0, period, 2.0 - period)


class BoundSpec(NamedTuple):
    """Box bounds with identity-on-interior clipped-reflection mapping to/from ``[0, 1]``."""

    low: jax.Array
    high: jax.Array

    @classmethod
    def from_arrays(cls, low: jax.Array, high: jax.Array) -> BoundSpec:
        low_arr = jnp.asarray(low)
        high_arr = jnp.asarray(high)
        dtype = jnp.result_type(low_arr, high_arr, jnp.float32)
        return cls(low=jnp.asarray(low_arr, dtype=dtype), high=jnp.asarray(high_arr, dtype=dtype))

    @property
    def dim(self) -> int:
        return int(self.low.shape[0])

    @property
    def span(self) -> jax.Array:
        return self.high - self.low

    def to_unit(self, x: jax.Array) -> jax.Array:
        """Map physical coordinates in ``[low, high]`` to normalized coordinates in ``[0, 1]``."""
        span = self.span
        safe_span = jnp.where(span > 0.0, span, jnp.ones_like(span))
        clipped = jnp.clip(x, self.low, self.high)
        return jnp.where(span > 0.0, (clipped - self.low) / safe_span, jnp.full_like(clipped, 0.5))

    def from_unit(self, u: jax.Array) -> jax.Array:
        """Map unconstrained unit coordinates smoothly into ``[low, high]`` via reflection."""
        folded = _reflect_unit(u)
        return jnp.clip(self.low + self.span * folded, self.low, self.high)


class _CMAHyperparams(NamedTuple):
    mu: int
    weights: jax.Array
    mueff: float
    cc: float
    cs: float
    c1: float
    cmu: float
    damps: float
    chi_n: float


def default_popsize(dim: int) -> int:
    """Standard Hansen CMA-ES population size for dimension ``dim``."""
    return max(4, 4 + int(3.0 * math.log(max(dim, 1))))


def _cma_hyperparams(dim: int, lam: int, dtype: jnp.dtype[Any]) -> _CMAHyperparams:
    mu = max(1, lam // 2)
    raw = [math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)]
    raw_sum = sum(raw)
    w_py = [v / raw_sum for v in raw]
    mueff = 1.0 / sum(v * v for v in w_py)
    cc = (4.0 + mueff / dim) / (dim + 4.0 + 2.0 * mueff / dim)
    cs = (mueff + 2.0) / (dim + mueff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((dim + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))
    return _CMAHyperparams(mu, jnp.asarray(w_py, dtype=dtype), mueff, cc, cs, c1, cmu, damps, chi_n)


def _eigh_psd(cov: jax.Array) -> tuple[jax.Array, jax.Array]:
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = jnp.linalg.eigh(sym)
    return jnp.maximum(eigvals, EIG_FLOOR), eigvecs


def _psd_floor(cov: jax.Array) -> jax.Array:
    eigvals, eigvecs = _eigh_psd(cov)
    rebuilt = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (rebuilt + rebuilt.T)


def _validate_popsize(popsize: int | None, dim: int) -> int:
    lam = default_popsize(dim) if popsize is None else int(popsize)
    if lam < 2:
        raise ValueError(f"popsize must be at least 2, got {lam}")
    return lam


def _prepare_tell(
    *,
    mean: jax.Array,
    sigma: jax.Array,
    candidates: jax.Array,
    losses: jax.Array,
    bounds: BoundSpec,
    hp: _CMAHyperparams,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    dtype = bounds.low.dtype
    cand_arr = jnp.asarray(candidates, dtype=dtype)
    loss_arr = jnp.asarray(losses, dtype=dtype)
    finite = jnp.isfinite(loss_arr)
    any_valid = jnp.any(finite)
    safe_losses = jnp.where(finite, loss_arr, jnp.inf)
    order = jnp.argsort(safe_losses)
    sel_idx = order[: hp.mu]
    masked_w = jnp.where(finite[sel_idx], hp.weights, jnp.zeros_like(hp.weights))
    w_sum = jnp.sum(masked_w)
    safe_w_sum = jnp.where(w_sum > 0.0, w_sum, jnp.ones_like(w_sum))
    eff_w = jnp.where(w_sum > 0.0, masked_w / safe_w_sum, hp.weights)
    safe_sigma = jnp.maximum(sigma, SIGMA_MIN)
    y_sel = ((bounds.to_unit(cand_arr) - mean) / safe_sigma)[sel_idx]
    y_w = jnp.sum(eff_w[:, None] * y_sel, axis=0)
    best_idx = sel_idx[0]
    best_cand = jnp.clip(cand_arr[best_idx], bounds.low, bounds.high)
    return safe_sigma, y_sel, y_w, eff_w, any_valid, best_cand, safe_losses[best_idx]


def _csa_update(
    *,
    ps: jax.Array,
    pc: jax.Array,
    sigma: jax.Array,
    y_w: jax.Array,
    c_step: jax.Array,
    generation: jax.Array,
    hp: _CMAHyperparams,
    dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    ps_new = (1.0 - hp.cs) * ps + math.sqrt(hp.cs * (2.0 - hp.cs) * hp.mueff) * c_step
    ps_norm = jnp.linalg.norm(ps_new)
    gen1 = (generation + 1).astype(ps.dtype)
    path_scale = jnp.sqrt(jnp.maximum(1.0 - (1.0 - hp.cs) ** (2.0 * gen1), EIG_FLOOR))
    hsig = (ps_norm / path_scale < (1.4 + 2.0 / (dim + 1.0)) * hp.chi_n).astype(ps.dtype)
    pc_new = (1.0 - hp.cc) * pc + hsig * math.sqrt(hp.cc * (2.0 - hp.cc) * hp.mueff) * y_w
    delta_h = (1.0 - hsig) * hp.cc * (2.0 - hp.cc)
    sigma_new = jnp.clip(sigma * jnp.exp((hp.cs / hp.damps) * (ps_norm / hp.chi_n - 1.0)), SIGMA_MIN, SIGMA_MAX)
    return ps_new, pc_new, delta_h, sigma_new


class CMAState(NamedTuple):
    """PyTree state for full-covariance CMA-ES in normalized ``[0, 1]`` space."""

    mean: jax.Array
    sigma: jax.Array
    cov: jax.Array
    pc: jax.Array
    ps: jax.Array
    generation: jax.Array
    best_x: jax.Array
    best_loss: jax.Array


def init_cma(low: jax.Array, high: jax.Array, popsize: int | None = None, sigma0: float = 0.3) -> CMAState:
    """Initialize a full-covariance CMA-ES state centered in ``[low, high]``."""
    bounds = BoundSpec.from_arrays(low, high)
    _validate_popsize(popsize, bounds.dim)
    dtype = bounds.low.dtype
    mean = jnp.full((bounds.dim,), 0.5, dtype=dtype)
    return CMAState(
        mean=mean,
        sigma=jnp.asarray(sigma0, dtype=dtype),
        cov=jnp.eye(bounds.dim, dtype=dtype),
        pc=jnp.zeros((bounds.dim,), dtype=dtype),
        ps=jnp.zeros((bounds.dim,), dtype=dtype),
        generation=jnp.asarray(0, dtype=jnp.int32),
        best_x=bounds.from_unit(mean),
        best_loss=jnp.asarray(jnp.inf, dtype=dtype),
    )


def cma_ask(
    key: jax.Array, state: CMAState, low: jax.Array, high: jax.Array, *, popsize: int | None = None
) -> jax.Array:
    """Sample ``(B, D)`` candidate vectors strictly inside ``[low, high]``."""
    bounds = BoundSpec.from_arrays(low, high)
    lam = _validate_popsize(popsize, bounds.dim)
    eigvals, eigvecs = _eigh_psd(state.cov)
    sqrt_cov = eigvecs * jnp.sqrt(eigvals)
    z = jax.random.normal(key, (lam, bounds.dim), dtype=bounds.low.dtype)
    return bounds.from_unit(state.mean + state.sigma * (z @ sqrt_cov.T))


def cma_tell(state: CMAState, candidates: jax.Array, losses: jax.Array, low: jax.Array, high: jax.Array) -> CMAState:
    """Update full-covariance CMA-ES state from evaluated candidates and losses."""
    bounds = BoundSpec.from_arrays(low, high)
    hp = _cma_hyperparams(bounds.dim, int(candidates.shape[0]), bounds.low.dtype)
    safe_sigma, y_sel, y_w, eff_w, any_valid, best_cand, gen_best = _prepare_tell(
        mean=state.mean, sigma=state.sigma, candidates=candidates, losses=losses, bounds=bounds, hp=hp
    )
    eigvals, eigvecs = _eigh_psd(state.cov)
    inv_sqrt_c = (eigvecs * (1.0 / jnp.sqrt(eigvals))) @ eigvecs.T
    ps_new, pc_new, delta_h, sigma_new = _csa_update(
        ps=state.ps,
        pc=state.pc,
        sigma=safe_sigma,
        y_w=y_w,
        c_step=inv_sqrt_c @ y_w,
        generation=state.generation,
        hp=hp,
        dim=bounds.dim,
    )
    mean_new = jnp.clip(state.mean + safe_sigma * y_w, 0.0, 1.0)
    rank_one = jnp.outer(pc_new, pc_new) + delta_h * state.cov
    rank_mu = jnp.einsum("i,ij,ik->jk", eff_w, y_sel, y_sel)
    cov_new = _psd_floor((1.0 - hp.c1 - hp.cmu) * state.cov + hp.c1 * rank_one + hp.cmu * rank_mu)
    improved = any_valid & (gen_best < state.best_loss)
    return CMAState(
        mean=jnp.where(any_valid, mean_new, state.mean),
        sigma=jnp.where(any_valid, sigma_new, state.sigma),
        cov=jnp.where(any_valid, cov_new, state.cov),
        pc=jnp.where(any_valid, pc_new, state.pc),
        ps=jnp.where(any_valid, ps_new, state.ps),
        generation=state.generation + jnp.asarray(1, dtype=jnp.int32),
        best_x=jnp.where(improved, best_cand, state.best_x),
        best_loss=jnp.where(improved, gen_best, state.best_loss),
    )


class SepCMAState(NamedTuple):
    """PyTree state for diagonal-covariance (separable) CMA-ES in ``[0, 1]`` space."""

    mean: jax.Array
    sigma: jax.Array
    diag_c: jax.Array
    pc: jax.Array
    ps: jax.Array
    generation: jax.Array
    best_x: jax.Array
    best_loss: jax.Array


def init_sep_cma(low: jax.Array, high: jax.Array, popsize: int | None = None, sigma0: float = 0.3) -> SepCMAState:
    """Initialize a separable CMA-ES state centered in ``[low, high]``."""
    bounds = BoundSpec.from_arrays(low, high)
    _validate_popsize(popsize, bounds.dim)
    dtype = bounds.low.dtype
    mean = jnp.full((bounds.dim,), 0.5, dtype=dtype)
    return SepCMAState(
        mean=mean,
        sigma=jnp.asarray(sigma0, dtype=dtype),
        diag_c=jnp.ones((bounds.dim,), dtype=dtype),
        pc=jnp.zeros((bounds.dim,), dtype=dtype),
        ps=jnp.zeros((bounds.dim,), dtype=dtype),
        generation=jnp.asarray(0, dtype=jnp.int32),
        best_x=bounds.from_unit(mean),
        best_loss=jnp.asarray(jnp.inf, dtype=dtype),
    )


def sep_cma_ask(
    key: jax.Array, state: SepCMAState, low: jax.Array, high: jax.Array, *, popsize: int | None = None
) -> jax.Array:
    """Sample ``(B, D)`` candidate vectors strictly inside ``[low, high]``."""
    bounds = BoundSpec.from_arrays(low, high)
    lam = _validate_popsize(popsize, bounds.dim)
    std = jnp.sqrt(jnp.maximum(state.diag_c, EIG_FLOOR))
    z = jax.random.normal(key, (lam, bounds.dim), dtype=bounds.low.dtype)
    return bounds.from_unit(state.mean + state.sigma * (z * std))


def sep_cma_tell(
    state: SepCMAState, candidates: jax.Array, losses: jax.Array, low: jax.Array, high: jax.Array
) -> SepCMAState:
    """Update separable CMA-ES state from evaluated candidates and losses."""
    bounds = BoundSpec.from_arrays(low, high)
    hp = _cma_hyperparams(bounds.dim, int(candidates.shape[0]), bounds.low.dtype)
    safe_sigma, y_sel, y_w, eff_w, any_valid, best_cand, gen_best = _prepare_tell(
        mean=state.mean, sigma=state.sigma, candidates=candidates, losses=losses, bounds=bounds, hp=hp
    )
    std = jnp.sqrt(jnp.maximum(state.diag_c, EIG_FLOOR))
    ps_new, pc_new, delta_h, sigma_new = _csa_update(
        ps=state.ps,
        pc=state.pc,
        sigma=safe_sigma,
        y_w=y_w,
        c_step=y_w / std,
        generation=state.generation,
        hp=hp,
        dim=bounds.dim,
    )
    mean_new = jnp.clip(state.mean + safe_sigma * y_w, 0.0, 1.0)
    scale = (bounds.dim + 2.0) / 3.0
    c1_sep = min(1.0, hp.c1 * scale)
    cmu_sep = min(1.0 - c1_sep, hp.cmu * scale)
    rank_mu = jnp.sum(eff_w[:, None] * (y_sel * y_sel), axis=0)
    diag_new = (
        (1.0 - c1_sep - cmu_sep) * state.diag_c
        + c1_sep * (pc_new * pc_new + delta_h * state.diag_c)
        + cmu_sep * rank_mu
    )
    diag_new = jnp.maximum(diag_new, EIG_FLOOR)
    improved = any_valid & (gen_best < state.best_loss)
    return SepCMAState(
        mean=jnp.where(any_valid, mean_new, state.mean),
        sigma=jnp.where(any_valid, sigma_new, state.sigma),
        diag_c=jnp.where(any_valid, diag_new, state.diag_c),
        pc=jnp.where(any_valid, pc_new, state.pc),
        ps=jnp.where(any_valid, ps_new, state.ps),
        generation=state.generation + jnp.asarray(1, dtype=jnp.int32),
        best_x=jnp.where(improved, best_cand, state.best_x),
        best_loss=jnp.where(improved, gen_best, state.best_loss),
    )


def _minimize_batched_entry(  # noqa: PLR0917 - positional, so `jax.jit` can mark static and donated args
    loss_fn: Callable[[jax.Array], jax.Array],
    state: CMAState,
    rng: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    generations: int,
    lam: int,
) -> CMAState:
    batched_loss = jax.vmap(loss_fn)

    def _step(carry: tuple[CMAState, jax.Array], _: None) -> tuple[tuple[CMAState, jax.Array], None]:
        st, k = carry
        k_next, k_ask = jax.random.split(k)
        candidates = cma_ask(k_ask, st, lo, hi, popsize=lam)
        losses = batched_loss(candidates)
        return (cma_tell(st, candidates, losses, lo, hi), k_next), None

    (final_state, _), _ = jax.lax.scan(_step, (state, rng), None, length=generations)
    return final_state


_JIT_MINIMIZE_DONATED = jax.jit(_minimize_batched_entry, donate_argnums=(1,), static_argnums=(0, 5, 6))
_JIT_MINIMIZE_KEPT = jax.jit(_minimize_batched_entry, static_argnums=(0, 5, 6))


def minimize_batched(
    loss_fn: Callable[[jax.Array], jax.Array],
    low: jax.Array,
    high: jax.Array,
    *,
    key: jax.Array,
    generations: int,
    popsize: int | None = None,
    sigma0: float = 0.3,
    donate_state: bool = True,
) -> CMAState:
    """Run full-covariance CMA-ES inside a single ``jit`` + ``lax.scan`` with zero host syncs.

    ``loss_fn`` accepts a single parameter vector of shape ``(D,)`` and returns a scalar loss;
    each generation evaluates the whole population via ``jax.vmap(loss_fn)``.
    """
    if generations < 0:
        raise ValueError(f"generations must be non-negative, got {generations}")
    bounds = BoundSpec.from_arrays(low, high)
    lam = _validate_popsize(popsize, bounds.dim)
    state0 = init_cma(bounds.low, bounds.high, popsize=lam, sigma0=sigma0)
    compiled = _JIT_MINIMIZE_DONATED if donate_state else _JIT_MINIMIZE_KEPT
    return compiled(loss_fn, state0, key, bounds.low, bounds.high, generations, lam)


def wasserstein_1d_samples(a: jax.Array, b: jax.Array) -> jax.Array:
    """Empirical 1D Wasserstein-1 distance between sample arrays ``a`` and ``b``.

    For equal-sized arrays uses sorted quantile L1 distance (differentiable and exact).
    For unequal lengths integrates ``|F_a(x) - F_b(x)|`` over the merged sorted support.
    """
    a_arr = jnp.asarray(a)
    b_arr = jnp.asarray(b)
    dtype = jnp.result_type(a_arr, b_arr, jnp.float32)
    a_f = jnp.asarray(a_arr, dtype=dtype)
    b_f = jnp.asarray(b_arr, dtype=dtype)
    if a_f.shape[-1] == b_f.shape[-1]:
        return jnp.mean(jnp.abs(jnp.sort(a_f, axis=-1) - jnp.sort(b_f, axis=-1)), axis=-1)
    sa = jnp.sort(a_f)
    sb = jnp.sort(b_f)
    merged = jnp.sort(jnp.concatenate([sa, sb], axis=0))
    left = merged[:-1]
    deltas = jnp.diff(merged)
    cdf_a = jnp.searchsorted(sa, left, side="right").astype(dtype) / float(sa.shape[0])
    cdf_b = jnp.searchsorted(sb, left, side="right").astype(dtype) / float(sb.shape[0])
    return jnp.sum(jnp.abs(cdf_a - cdf_b) * deltas)


def sliced_wasserstein_2d(
    a: jax.Array,
    b: jax.Array,
    *,
    key: jax.Array | None = None,
    num_projections: int = 64,
    seed: int = 0,
) -> jax.Array:
    """2D sliced Wasserstein-1 distance using fixed seeded unit projection angles.

    Runs in ``O(K * N log N)`` on GPU instead of ``O(N^3)`` CPU linear programming.
    """
    if num_projections < 1:
        raise ValueError(f"num_projections must be at least 1, got {num_projections}")
    a_arr = jnp.asarray(a)
    b_arr = jnp.asarray(b)
    dtype = jnp.result_type(a_arr, b_arr, jnp.float32)
    a_f = jnp.asarray(a_arr, dtype=dtype)
    b_f = jnp.asarray(b_arr, dtype=dtype)
    proj_key = jax.random.key(seed) if key is None else key
    angles = jax.random.uniform(proj_key, (num_projections,), minval=0.0, maxval=jnp.pi, dtype=dtype)
    dirs = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    proj_a = a_f @ dirs.T
    proj_b = b_f @ dirs.T
    distances = jax.vmap(wasserstein_1d_samples, in_axes=(1, 1))(proj_a, proj_b)
    return jnp.mean(distances)


__all__ = [
    "EIG_FLOOR",
    "SIGMA_MAX",
    "SIGMA_MIN",
    "BoundSpec",
    "CMAState",
    "SepCMAState",
    "cma_ask",
    "cma_tell",
    "default_popsize",
    "init_cma",
    "init_sep_cma",
    "minimize_batched",
    "sep_cma_ask",
    "sep_cma_tell",
    "sliced_wasserstein_2d",
    "wasserstein_1d_samples",
]
