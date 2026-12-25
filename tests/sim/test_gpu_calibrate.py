"""Unit tests for the pure-JAX batched GPU calibration optimizer and Wasserstein losses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from mapgen.sim.gpu_calibrate import (
    EIG_FLOOR,
    BoundSpec,
    CMAState,
    SepCMAState,
    cma_ask,
    cma_tell,
    default_popsize,
    init_cma,
    init_sep_cma,
    minimize_batched,
    sep_cma_ask,
    sep_cma_tell,
    sliced_wasserstein_2d,
    wasserstein_1d_samples,
)


def _rotation_matrix(dim: int, seed: int) -> jax.Array:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(mat)
    return jnp.asarray(q, dtype=jnp.float32)


def test_bound_spec_round_trip_and_containment() -> None:
    low = jnp.array([0.5, 0.1, 0.2], dtype=jnp.float32)
    high = jnp.array([2.0, 1.5, 5.0], dtype=jnp.float32)
    bounds = BoundSpec.from_arrays(low, high)
    assert bounds.dim == 3

    interior = jnp.array([[0.5, 0.1, 0.2], [1.25, 0.8, 2.6], [2.0, 1.5, 5.0]], dtype=jnp.float32)
    recovered = bounds.from_unit(bounds.to_unit(interior))
    np.testing.assert_allclose(np.asarray(recovered), np.asarray(interior), atol=1e-6)

    wild = jnp.array([[-10.0, 3.7, 100.25], [-0.3, 1.2, 2.8]], dtype=jnp.float32)
    mapped = bounds.from_unit(wild)
    assert bool(jnp.all(mapped >= low))
    assert bool(jnp.all(mapped <= high))


def test_bound_spec_handles_fixed_parameter() -> None:
    low = jnp.array([1.0, 2.0], dtype=jnp.float32)
    high = jnp.array([1.0, 4.0], dtype=jnp.float32)
    bounds = BoundSpec.from_arrays(low, high)
    u = bounds.to_unit(jnp.array([1.0, 3.0], dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(u)))
    x = bounds.from_unit(jnp.array([-2.0, 0.5], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(x), np.array([1.0, 3.0]), atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_wasserstein_1d_matches_scipy_equal_sizes(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.normal(loc=1.5, scale=2.0, size=256).astype(np.float32)
    b = rng.normal(loc=-0.7, scale=0.8, size=256).astype(np.float32)
    expected = float(wasserstein_distance(a, b))
    actual = float(wasserstein_1d_samples(jnp.asarray(a), jnp.asarray(b)))
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_wasserstein_1d_matches_scipy_unequal_sizes_and_is_differentiable() -> None:
    a = np.array([0.0, 2.0, 2.0, 5.0], dtype=np.float32)
    b = np.array([1.0, 3.0, 4.0], dtype=np.float32)
    expected = float(wasserstein_distance(a, b))
    actual = float(wasserstein_1d_samples(jnp.asarray(a), jnp.asarray(b)))
    np.testing.assert_allclose(actual, expected, atol=1e-5)

    def objective(shift: jax.Array) -> jax.Array:
        return wasserstein_1d_samples(jnp.array([0.0, 1.0, 2.0]) + shift, jnp.array([2.0, 3.0, 4.0]))

    grad = float(jax.grad(objective)(jnp.array(0.0, dtype=jnp.float32)))
    np.testing.assert_allclose(grad, -1.0, atol=1e-5)


def test_sliced_wasserstein_2d_properties() -> None:
    rng = np.random.default_rng(7)
    a = jnp.asarray(rng.normal(size=(128, 2)).astype(np.float32))
    b = jnp.asarray(rng.normal(loc=[3.0, -2.0], scale=[0.5, 1.5], size=(128, 2)).astype(np.float32))

    identity = float(sliced_wasserstein_2d(a, a, num_projections=64, seed=3))
    assert identity == 0.0

    ab = sliced_wasserstein_2d(a, b, num_projections=64, seed=3)
    ba = sliced_wasserstein_2d(b, a, num_projections=64, seed=3)
    assert float(ab) > 1.0
    np.testing.assert_array_equal(np.asarray(ab), np.asarray(ba))

    shift = jnp.array([12.5, -7.25], dtype=jnp.float32)
    shifted = sliced_wasserstein_2d(a + shift, b + shift, num_projections=64, seed=3)
    np.testing.assert_allclose(float(shifted), float(ab), rtol=1e-5, atol=1e-5)

    scaled = sliced_wasserstein_2d(3.5 * a, 3.5 * b, num_projections=64, seed=3)
    np.testing.assert_allclose(float(scaled), 3.5 * float(ab), rtol=1e-5, atol=1e-5)

    k = jax.random.key(99)
    d1 = sliced_wasserstein_2d(a, b, key=k, num_projections=32)
    d2 = sliced_wasserstein_2d(a, b, key=k, num_projections=32)
    d3 = sliced_wasserstein_2d(a, b, key=jax.random.key(100), num_projections=32)
    np.testing.assert_array_equal(np.asarray(d1), np.asarray(d2))
    assert float(d1) != float(d3)


def test_cma_converges_on_3d_correlated_ellipsoid() -> None:
    low = jnp.array([0.5, 0.1, 0.2], dtype=jnp.float32)
    high = jnp.array([2.0, 1.5, 5.0], dtype=jnp.float32)
    target = jnp.array([1.3, 0.45, 2.7], dtype=jnp.float32)
    rot = _rotation_matrix(3, seed=11)
    scales = jnp.array([1.0, 25.0, 100.0], dtype=jnp.float32)

    def loss_fn(x: jax.Array) -> jax.Array:
        delta = (x - target) @ rot
        return jnp.sum(scales * (delta * delta))

    state = minimize_batched(loss_fn, low, high, key=jax.random.key(5), generations=120, popsize=12, sigma0=0.3)
    assert isinstance(state, CMAState)
    assert int(state.generation) == 120
    assert bool(jnp.all(state.best_x >= low))
    assert bool(jnp.all(state.best_x <= high))
    assert float(state.best_loss) < 1e-3
    assert float(jnp.max(jnp.abs(state.best_x - target))) < 1e-3


def test_cma_converges_on_8d_correlated_ellipsoid() -> None:
    dim = 8
    low = jnp.full((dim,), -2.0, dtype=jnp.float32)
    high = jnp.full((dim,), 2.0, dtype=jnp.float32)
    target = jnp.linspace(-0.8, 0.9, dim, dtype=jnp.float32)
    rot = _rotation_matrix(dim, seed=21)
    scales = jnp.logspace(0.0, 2.0, dim, dtype=jnp.float32)

    def loss_fn(x: jax.Array) -> jax.Array:
        delta = (x - target) @ rot
        return jnp.sum(scales * (delta * delta))

    state = minimize_batched(loss_fn, low, high, key=jax.random.key(13), generations=220, popsize=16, sigma0=0.3)
    assert bool(jnp.all(state.best_x >= low))
    assert bool(jnp.all(state.best_x <= high))
    assert float(state.best_loss) < 1e-3
    assert float(jnp.max(jnp.abs(state.best_x - target))) < 1e-3


def test_cma_converges_on_3d_rosenbrock() -> None:
    low = jnp.full((3,), -2.0, dtype=jnp.float32)
    high = jnp.full((3,), 3.0, dtype=jnp.float32)
    target = jnp.ones((3,), dtype=jnp.float32)

    def rosenbrock(x: jax.Array) -> jax.Array:
        return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)

    state = minimize_batched(rosenbrock, low, high, key=jax.random.key(19), generations=220, popsize=16, sigma0=0.3)
    assert bool(jnp.all(state.best_x >= low))
    assert bool(jnp.all(state.best_x <= high))
    assert float(state.best_loss) < 1e-3
    assert float(jnp.max(jnp.abs(state.best_x - target))) < 1e-2


def test_sep_cma_converges_on_scaled_quadratic() -> None:
    dim = 6
    low = jnp.full((dim,), -3.0, dtype=jnp.float32)
    high = jnp.full((dim,), 3.0, dtype=jnp.float32)
    target = jnp.linspace(-1.0, 1.2, dim, dtype=jnp.float32)
    scales = jnp.logspace(0.0, 2.0, dim, dtype=jnp.float32)
    popsize = max(default_popsize(dim), 12)

    state = init_sep_cma(low, high, popsize=popsize, sigma0=0.3)
    assert isinstance(state, SepCMAState)
    key = jax.random.key(31)
    for _ in range(140):
        key, k_ask = jax.random.split(key)
        cand = sep_cma_ask(k_ask, state, low, high, popsize=popsize)
        assert bool(jnp.all(cand >= low))
        assert bool(jnp.all(cand <= high))
        losses = jnp.sum(scales * ((cand - target) ** 2), axis=-1)
        state = sep_cma_tell(state, cand, losses, low, high)

    assert int(state.generation) == 140
    assert float(state.best_loss) < 1e-3
    assert float(jnp.max(jnp.abs(state.best_x - target))) < 1e-2


def test_cma_ignores_non_finite_losses_without_poisoning() -> None:
    low = jnp.array([0.0, 0.0, 0.0], dtype=jnp.float32)
    high = jnp.array([2.0, 2.0, 2.0], dtype=jnp.float32)
    state = init_cma(low, high, popsize=8, sigma0=0.3)
    cand = cma_ask(jax.random.key(0), state, low, high, popsize=8)

    # Fewer than mu=4 finite candidates: NaN, +inf, and -inf must not poison state.
    mixed_losses = jnp.array([jnp.nan, jnp.inf, -jnp.inf, 1.5, jnp.nan, 0.4, jnp.inf, jnp.nan], dtype=jnp.float32)
    next_state = cma_tell(state, cand, mixed_losses, low, high)
    assert bool(jnp.all(jnp.isfinite(next_state.mean)))
    assert bool(jnp.all(jnp.isfinite(next_state.cov)))
    assert bool(jnp.isfinite(next_state.sigma))
    assert float(next_state.best_loss) == pytest.approx(0.4, abs=1e-6)
    eigvals = jnp.linalg.eigvalsh(0.5 * (next_state.cov + next_state.cov.T))
    assert float(jnp.min(eigvals)) >= EIG_FLOOR * 0.5

    # All non-finite generation leaves parameters and best loss unchanged.
    all_bad = jnp.full((8,), jnp.nan, dtype=jnp.float32)
    after_bad = cma_tell(next_state, cand, all_bad, low, high)
    np.testing.assert_array_equal(np.asarray(after_bad.mean), np.asarray(next_state.mean))
    np.testing.assert_array_equal(np.asarray(after_bad.cov), np.asarray(next_state.cov))
    np.testing.assert_array_equal(np.asarray(after_bad.sigma), np.asarray(next_state.sigma))
    np.testing.assert_array_equal(np.asarray(after_bad.best_loss), np.asarray(next_state.best_loss))
    assert int(after_bad.generation) == int(next_state.generation) + 1


def test_minimize_batched_determinism_and_key_divergence() -> None:
    low = jnp.array([-1.0, -1.0, -1.0], dtype=jnp.float32)
    high = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)

    def sphere(x: jax.Array) -> jax.Array:
        return jnp.sum((x - 0.25) ** 2)

    r1 = minimize_batched(sphere, low, high, key=jax.random.key(7), generations=15, popsize=10, donate_state=True)
    r2 = minimize_batched(sphere, low, high, key=jax.random.key(7), generations=15, popsize=10, donate_state=False)
    r3 = minimize_batched(sphere, low, high, key=jax.random.key(8), generations=15, popsize=10, donate_state=True)

    for a, b in zip(r1, r2, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(r1.mean), np.asarray(r3.mean))


def test_minimize_batched_jit_disable_jit_and_zero_host_callbacks() -> None:
    low = jnp.array([-1.0, -1.0], dtype=jnp.float32)
    high = jnp.array([1.0, 1.0], dtype=jnp.float32)

    def sphere(x: jax.Array) -> jax.Array:
        return jnp.sum(x * x)

    key = jax.random.key(123)
    jitted = minimize_batched(sphere, low, high, key=key, generations=10, popsize=8)
    with jax.disable_jit():
        eager = minimize_batched(sphere, low, high, key=key, generations=10, popsize=8)

    np.testing.assert_allclose(np.asarray(jitted.best_x), np.asarray(eager.best_x), atol=1e-5)
    np.testing.assert_allclose(float(jitted.best_loss), float(eager.best_loss), atol=1e-5)

    jaxpr = jax.make_jaxpr(lambda k: minimize_batched(sphere, low, high, key=k, generations=4, popsize=8))(key)
    rendered = str(jaxpr)
    for forbidden in ("pure_callback", "io_callback", "debug_callback", "host_callback"):
        assert forbidden not in rendered
