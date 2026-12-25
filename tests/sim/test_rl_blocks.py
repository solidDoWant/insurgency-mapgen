"""Unit tests for standalone pure-JAX RL building blocks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from mapgen.sim.rl_dist import (
    beta_log_prob,
    beta_mode,
    beta_sample,
    tanh_gaussian_entropy_proxy,
    tanh_gaussian_log_prob,
    tanh_gaussian_mode,
    tanh_gaussian_sample,
)
from mapgen.sim.rl_league import her_relabel, pfsp_sample, pfsp_weights
from mapgen.sim.rl_norm import (
    init_popart,
    init_running_stats,
    normalize_obs,
    popart_denormalize,
    popart_normalize,
    popart_update,
    symexp,
    symlog,
    twohot_decode,
    twohot_encode,
    update_running_stats,
)
from mapgen.sim.rl_ppo import (
    PPOBatch,
    PPOHyperParams,
    cast_bf16,
    cast_fp32,
    compute_gae,
    make_donated_update,
    ppo_minibatch_update,
)
from mapgen.sim.rl_rnn import GRUCellBlock, gru_scan, init_gru_carry, shuffle_trajectory_chunks


def test_running_stats_matches_numpy_multi_batch() -> None:
    rng = np.random.default_rng(7)
    batches = [
        rng.normal(loc=100.0, scale=2.5, size=(13, 5)).astype(np.float32),
        rng.normal(loc=103.0, scale=0.8, size=(29, 5)).astype(np.float32),
        rng.normal(loc=98.5, scale=4.1, size=(7, 3, 5)).astype(np.float32),
    ]

    stats = init_running_stats((5,))
    for b in batches:
        stats = update_running_stats(stats, jnp.asarray(b))

    combined = np.concatenate([b.reshape(-1, 5) for b in batches], axis=0)
    np.testing.assert_allclose(np.asarray(stats.mean), combined.mean(axis=0), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(stats.var), combined.var(axis=0), rtol=1e-4, atol=1e-4)
    assert float(stats.count) == float(combined.shape[0])

    # Normalization clips outliers symmetrically.
    outliers = jnp.array([[1e6, -1e6, 100.0, 100.0, 100.0]], dtype=jnp.float32)
    normed = normalize_obs(outliers, stats, clip=5.0)
    assert float(normed[0, 0]) == pytest.approx(5.0)
    assert float(normed[0, 1]) == pytest.approx(-5.0)


def test_running_stats_empty_batch_is_noop() -> None:
    stats = update_running_stats(init_running_stats((3,)), jnp.ones((4, 3), dtype=jnp.float32))
    same = update_running_stats(stats, jnp.empty((0, 3), dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(same.mean), np.asarray(stats.mean))
    np.testing.assert_array_equal(np.asarray(same.var), np.asarray(stats.var))
    np.testing.assert_array_equal(np.asarray(same.count), np.asarray(stats.count))


def test_symlog_symexp_roundtrip() -> None:
    xs = jnp.array([-1e5, -100.0, -1.5, -1e-4, 0.0, 1e-4, 1.5, 100.0, 1e5], dtype=jnp.float32)
    recovered = symexp(symlog(xs))
    np.testing.assert_allclose(np.asarray(recovered), np.asarray(xs), rtol=1e-5, atol=1e-6)


def test_twohot_encode_decode_exact_expectation() -> None:
    xs = jnp.array([-1e4, -50.0, -3.25, -0.1, 0.0, 0.37, 12.8, 5e3], dtype=jnp.float32)
    probs = twohot_encode(xs, num_bins=255, low=-20.0, high=20.0, use_symlog=True)
    assert probs.shape == (xs.shape[0], 255)
    np.testing.assert_allclose(np.asarray(jnp.sum(probs, axis=-1)), np.ones(xs.shape[0]), atol=1e-6)
    assert bool(jnp.all(probs >= 0.0))

    decoded = twohot_decode(probs, low=-20.0, high=20.0, from_logits=False, use_symlog=True)
    np.testing.assert_allclose(np.asarray(decoded), np.asarray(xs), rtol=1e-4, atol=1e-5)

    # Linear (non-symlog) mode also matches exact expectation and boundary clamping.
    lin_xs = jnp.array([-10.0, -2.3, 0.0, 3.7, 10.0], dtype=jnp.float32)
    lin_probs = twohot_encode(lin_xs, num_bins=41, low=-5.0, high=5.0, use_symlog=False)
    lin_dec = twohot_decode(lin_probs, low=-5.0, high=5.0, from_logits=False, use_symlog=False)
    np.testing.assert_allclose(np.asarray(lin_dec), np.clip(np.asarray(lin_xs), -5.0, 5.0), atol=1e-5)

    # Decoding from logits stays finite and within bin range.
    logits = jnp.zeros((3, 11), dtype=jnp.float32)
    assert np.allclose(
        np.asarray(twohot_decode(logits, low=-5.0, high=5.0, from_logits=True, use_symlog=False)),
        0.0,
        atol=1e-6,
    )


@pytest.mark.parametrize("beta", [None, 0.25])
@pytest.mark.parametrize("head_shape", [(), (3,)])
def test_popart_exact_output_invariance(beta: float | None, head_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(11)
    hidden_dim = 8
    out_dim = 1 if head_shape == () else head_shape[0]
    x = jnp.asarray(rng.normal(size=(16, hidden_dim)).astype(np.float32))
    kernel = jnp.asarray(rng.normal(scale=0.3, size=(hidden_dim, out_dim)).astype(np.float32))
    bias = jnp.asarray(rng.normal(scale=0.2, size=(out_dim,)).astype(np.float32))
    state = init_popart(head_shape)

    target_batches = [
        jnp.asarray(rng.normal(loc=10.0, scale=4.0, size=(32, *head_shape)).astype(np.float32)),
        jnp.asarray(rng.normal(loc=-25.0, scale=15.0, size=(32, *head_shape)).astype(np.float32)),
    ]

    for targets in target_batches:
        pred_before = popart_denormalize(x @ kernel + bias, state)
        state, kernel, bias = popart_update(state, kernel, bias, targets, beta=beta)
        pred_after = popart_denormalize(x @ kernel + bias, state)
        np.testing.assert_allclose(np.asarray(pred_after), np.asarray(pred_before), rtol=1e-5, atol=1e-5)

        normed_t = popart_normalize(targets, state)
        recovered_t = popart_denormalize(normed_t, state)
        np.testing.assert_allclose(np.asarray(recovered_t), np.asarray(targets), rtol=1e-5, atol=1e-4)


def test_tanh_gaussian_log_prob_matches_numerical_density_and_integral() -> None:
    mean = jnp.array([0.4], dtype=jnp.float32)
    log_std = jnp.array([-0.2], dtype=jnp.float32)

    # Integrate p(a) over (-1, 1) via fine Riemann grid: should equal 1.0.
    grid = jnp.linspace(-0.999, 0.999, 20001, dtype=jnp.float32)
    lps = jax.vmap(lambda a: tanh_gaussian_log_prob(mean, log_std, jnp.array([a])))(grid)
    integral = float(np.trapezoid(np.exp(np.asarray(lps)), np.asarray(grid)))
    assert integral == pytest.approx(1.0, abs=2e-3)

    # Compare against finite-difference change-of-variables |du/da| * p_gauss(u).
    std = float(np.exp(float(log_std[0])))
    mu = float(mean[0])
    for a_val in (-0.85, -0.2, 0.0, 0.55, 0.92):
        h = 1e-4
        u_hi = np.arctanh(a_val + h)
        u_lo = np.arctanh(a_val - h)
        abs_du_da = (u_hi - u_lo) / (2.0 * h)
        u = np.arctanh(a_val)
        gauss_pdf = (1.0 / (std * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((u - mu) / std) ** 2)
        expected_lp = float(np.log(gauss_pdf * abs_du_da))
        got_lp = float(tanh_gaussian_log_prob(mean, log_std, jnp.array([a_val], dtype=jnp.float32)))
        assert got_lp == pytest.approx(expected_lp, abs=1e-4)


def test_tanh_gaussian_saturation_gradients_finite_and_helpers() -> None:
    mean = jnp.array([0.1, -0.3, 2.0], dtype=jnp.float32)
    log_std = jnp.array([-0.5, 0.0, -1.0], dtype=jnp.float32)
    saturated_action = jnp.array([1.0, -1.0, 0.9999999], dtype=jnp.float32)

    def _loss(m: jax.Array, ls: jax.Array) -> jax.Array:
        return tanh_gaussian_log_prob(m, ls, saturated_action)

    val, (g_mean, g_log_std) = jax.value_and_grad(_loss, argnums=(0, 1))(mean, log_std)
    assert bool(jnp.isfinite(val))
    assert bool(jnp.all(jnp.isfinite(g_mean)))
    assert bool(jnp.all(jnp.isfinite(g_log_std)))

    # Sampling stays strictly within [-1, 1] and matches mode helper.
    key = jax.random.PRNGKey(0)
    action, lp = tanh_gaussian_sample(key, mean, log_std)
    assert bool(jnp.all((action >= -1.0) & (action <= 1.0)))
    assert bool(jnp.isfinite(lp))
    np.testing.assert_allclose(np.asarray(tanh_gaussian_mode(mean)), np.tanh(np.asarray(mean)), atol=1e-6)

    ent_cf = tanh_gaussian_entropy_proxy(mean, log_std)
    ent_mc = tanh_gaussian_entropy_proxy(mean, log_std, key=key, num_samples=256)
    assert bool(jnp.isfinite(ent_cf))
    assert bool(jnp.isfinite(ent_mc))
    # Tanh squashing strictly reduces differential entropy relative to raw Gaussian.
    assert float(ent_mc) < float(ent_cf)


def test_beta_distribution_log_prob_grads_and_mode() -> None:
    alpha = jnp.array([2.0, 1.0, 1.0, 5.0], dtype=jnp.float32)
    beta = jnp.array([4.0, 1.0, 3.0, 1.0], dtype=jnp.float32)
    modes = beta_mode(alpha, beta)
    np.testing.assert_allclose(np.asarray(modes), np.array([0.25, 0.5, 0.0, 1.0]), atol=1e-6)

    # Integral over (0, 1) matches 1.0.
    grid = jnp.linspace(1e-4, 1.0 - 1e-4, 20001, dtype=jnp.float32)
    a1 = jnp.array([2.5], dtype=jnp.float32)
    b1 = jnp.array([3.5], dtype=jnp.float32)
    lps = jax.vmap(lambda z: beta_log_prob(a1, b1, jnp.array([z])))(grid)
    assert float(np.trapezoid(np.exp(np.asarray(lps)), np.asarray(grid))) == pytest.approx(1.0, abs=1e-3)

    # Finite values and gradients at boundary samples.
    edge_x = jnp.array([0.0, 1.0, 0.5, 0.9999999], dtype=jnp.float32)
    val, (ga, gb) = jax.value_and_grad(lambda a, b: beta_log_prob(a, b, edge_x), argnums=(0, 1))(alpha, beta)
    assert bool(jnp.isfinite(val))
    assert bool(jnp.all(jnp.isfinite(ga)))
    assert bool(jnp.all(jnp.isfinite(gb)))

    # Sampling respects open unit interval.
    sample = beta_sample(jax.random.PRNGKey(3), alpha, beta)
    assert bool(jnp.all((sample > 0.0) & (sample < 1.0)))


def test_compute_gae_terminated_vs_truncated_hand_computed() -> None:
    gamma = 0.9
    lam = 0.8
    # Two parallel envs over T=3:
    # Env 0: true termination at t=1 (cuts bootstrap and carry), fresh episode at t=2.
    # Env 1: time-limit truncation at t=1 (keeps bootstrap_values[1], cuts carry across reset).
    rewards = jnp.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=jnp.float32)
    values = jnp.array([[0.5, 0.5], [1.0, 1.0], [0.2, 0.2]], dtype=jnp.float32)
    bootstrap_values = jnp.array([[0.0, 0.0], [99.0, 5.0], [4.0, 6.0]], dtype=jnp.float32)
    terminated = jnp.array([[False, False], [True, False], [False, False]])
    truncated = jnp.array([[False, False], [False, True], [False, False]])

    adv, ret = compute_gae(rewards, values, bootstrap_values, terminated, truncated, gamma=gamma, gae_lambda=lam)

    # Env 0 hand calculation:
    e0_d2 = 3.0 + gamma * 4.0 - 0.2
    e0_a2 = e0_d2
    e0_d1 = 2.0 + gamma * 0.0 - 1.0  # terminated: no bootstrap, no carry
    e0_a1 = e0_d1
    e0_d0 = 1.0 + gamma * 1.0 - 0.5
    e0_a0 = e0_d0 + gamma * lam * e0_a1

    # Env 1 hand calculation:
    e1_d2 = 3.0 + gamma * 6.0 - 0.2
    e1_a2 = e1_d2
    e1_d1 = 2.0 + gamma * 5.0 - 1.0  # truncated: keeps bootstrap=5.0, cuts carry
    e1_a1 = e1_d1
    e1_d0 = 1.0 + gamma * 1.0 - 0.5
    e1_a0 = e1_d0 + gamma * lam * e1_a1

    expected_adv = np.array([[e0_a0, e1_a0], [e0_a1, e1_a1], [e0_a2, e1_a2]], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(adv), expected_adv, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ret), expected_adv + np.asarray(values), rtol=1e-5, atol=1e-5)

    # Final-step-only (B,) bootstrap shape also works properly.
    adv_b, _ = compute_gae(
        rewards,
        values,
        jnp.array([4.0, 6.0], dtype=jnp.float32),
        jnp.array([[False, False], [True, False], [False, False]]),
        jnp.array([[False, False], [False, False], [False, False]]),
        gamma=gamma,
        gae_lambda=lam,
    )
    np.testing.assert_allclose(np.asarray(adv_b[:, 0]), expected_adv[:, 0], rtol=1e-5, atol=1e-5)


def _make_synthetic_ppo_setup() -> tuple[dict[str, jax.Array], PPOBatch, optax.GradientTransformation]:
    key = jax.random.PRNGKey(42)
    k_obs, k_act = jax.random.split(key)
    n = 32
    d = 4
    obs = jax.random.normal(k_obs, (n, d), dtype=jnp.float32)
    actions = jax.random.bernoulli(k_act, 0.5, shape=(n,)).astype(jnp.int32)
    params = {
        "w_pi": jnp.zeros((d, 2), dtype=jnp.float32),
        "b_pi": jnp.zeros((2,), dtype=jnp.float32),
        "w_v": jnp.zeros((d,), dtype=jnp.float32),
        "b_v": jnp.zeros((), dtype=jnp.float32),
    }
    target_v = jnp.sum(obs * jnp.array([1.0, -0.5, 0.25, 0.75]), axis=-1)
    adv = jnp.where(actions == 1, 1.0, -1.0).astype(jnp.float32)
    old_lp = jnp.full((n,), -np.log(2.0), dtype=jnp.float32)
    old_v = jnp.zeros((n,), dtype=jnp.float32)
    batch = PPOBatch(obs=obs, actions=actions, old_log_probs=old_lp, old_values=old_v, advantages=adv, returns=target_v)
    return params, batch, optax.adam(5e-2)


def _synthetic_eval(
    params: dict[str, jax.Array],
    obs: jax.Array,
    actions: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    logits = obs @ params["w_pi"] + params["b_pi"]
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probs = jnp.exp(log_probs)
    chosen_lp = log_probs[jnp.arange(actions.shape[0]), actions]
    entropy = -jnp.sum(probs * log_probs, axis=-1)
    values = obs @ params["w_v"] + params["b_v"]
    return chosen_lp, values, entropy


def test_ppo_minibatch_update_improves_and_matches_jit_and_disable_jit() -> None:
    params, batch, optimizer = _make_synthetic_ppo_setup()
    opt_state = optimizer.init(params)
    hp = PPOHyperParams(num_minibatches=4, num_epochs=4, target_kl=10.0, value_clip_eps=10.0)
    key = jax.random.PRNGKey(99)

    _, v_before, _ = _synthetic_eval(params, batch.obs, batch.actions)
    mse_before = float(jnp.mean(jnp.square(v_before - batch.returns)))

    jit_step = jax.jit(lambda k, p, o, b: ppo_minibatch_update(k, p, o, optimizer, b, eval_fn=_synthetic_eval, hp=hp))
    p_jit, _o_jit, metrics_jit = jit_step(key, params, opt_state, batch)

    with jax.disable_jit():
        p_eager, _o_eager, metrics_eager = ppo_minibatch_update(
            key, params, opt_state, optimizer, batch, eval_fn=_synthetic_eval, hp=hp
        )

    np.testing.assert_allclose(np.asarray(p_jit["w_v"]), np.asarray(p_eager["w_v"]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(metrics_jit["value_loss"]), np.asarray(metrics_eager["value_loss"]), atol=1e-5
    )
    assert float(metrics_jit["epochs_run"]) == 4.0

    _, v_after, _ = _synthetic_eval(p_jit, batch.obs, batch.actions)
    mse_after = float(jnp.mean(jnp.square(v_after - batch.returns)))
    assert mse_after < mse_before

    # Expected metric keys are all present and finite.
    expected_keys = {
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "explained_variance",
        "epochs_run",
    }
    assert set(metrics_jit.keys()) == expected_keys
    assert all(bool(jnp.isfinite(val)) for val in metrics_jit.values())


def test_ppo_kl_early_stopping_triggers() -> None:
    params, batch, optimizer = _make_synthetic_ppo_setup()
    opt_state = optimizer.init(params)
    hp = PPOHyperParams(num_minibatches=4, num_epochs=6, target_kl=1e-6)
    _, _, metrics = ppo_minibatch_update(
        jax.random.PRNGKey(1), params, opt_state, optimizer, batch, eval_fn=_synthetic_eval, hp=hp
    )
    assert float(metrics["epochs_run"]) == 1.0


def test_ppo_bf16_mixed_precision_keeps_fp32_master_weights() -> None:
    params, batch, optimizer = _make_synthetic_ppo_setup()
    opt_state = optimizer.init(params)
    hp = PPOHyperParams(num_minibatches=4, num_epochs=2, target_kl=None, use_bf16=True)

    # Helpers preserve non-floating leaves.
    mixed = cast_bf16({"f": params["w_v"], "i": batch.actions})
    assert mixed["f"].dtype == jnp.bfloat16
    assert mixed["i"].dtype == jnp.int32
    assert cast_fp32(mixed)["f"].dtype == jnp.float32

    new_params, _new_opt, metrics = ppo_minibatch_update(
        jax.random.PRNGKey(5), params, opt_state, optimizer, batch, eval_fn=_synthetic_eval, hp=hp
    )
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(new_params))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(new_params))
    assert all(bool(jnp.isfinite(val)) for val in metrics.values())


def test_make_donated_update_matches_regular_jit() -> None:
    params, batch, optimizer = _make_synthetic_ppo_setup()
    opt_state = optimizer.init(params)
    hp = PPOHyperParams(num_minibatches=4, num_epochs=2, target_kl=None)

    def _step(
        p: dict[str, jax.Array],
        o: optax.OptState,
        k: jax.Array,
        b: PPOBatch,
    ) -> tuple[dict[str, jax.Array], optax.OptState, dict[str, jax.Array]]:
        return ppo_minibatch_update(k, p, o, optimizer, b, eval_fn=_synthetic_eval, hp=hp)

    key = jax.random.PRNGKey(12)
    p_ref, _, m_ref = jax.jit(_step)(params, opt_state, key, batch)
    donated_step = make_donated_update(_step, donate_argnums=(0, 1))
    p_don, _, m_don = donated_step(params, opt_state, key, batch)

    np.testing.assert_allclose(np.asarray(p_don["w_pi"]), np.asarray(p_ref["w_pi"]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(m_don["policy_loss"]), np.asarray(m_ref["policy_loss"]), atol=1e-6)


def test_gru_scan_resets_hidden_state_at_episode_boundary() -> None:
    hidden_size = 6
    batch_size = 2
    in_dim = 4
    t1, t2 = 4, 5

    cell = GRUCellBlock(hidden_size=hidden_size)
    k_init, k_x1, k_x2 = jax.random.split(jax.random.PRNGKey(7), 3)
    dummy_c = init_gru_carry(batch_size, hidden_size)
    dummy_x = jnp.zeros((batch_size, in_dim), dtype=jnp.float32)
    dummy_d = jnp.zeros((batch_size,), dtype=jnp.bool_)
    params = cell.init(k_init, dummy_c, dummy_x, dummy_d)

    x1 = jax.random.normal(k_x1, (t1, batch_size, in_dim), dtype=jnp.float32)
    x2 = jax.random.normal(k_x2, (t2, batch_size, in_dim), dtype=jnp.float32)
    x_cat = jnp.concatenate([x1, x2], axis=0)
    done_cat = jnp.zeros((t1 + t2, batch_size), dtype=jnp.bool_).at[t1, :].set(True)

    _, out_cat = gru_scan(cell.apply, params, init_gru_carry(batch_size, hidden_size), x_cat, done_cat)
    _, out_fresh = gru_scan(
        cell.apply,
        params,
        init_gru_carry(batch_size, hidden_size),
        x2,
        jnp.zeros((t2, batch_size), dtype=jnp.bool_),
    )
    np.testing.assert_array_equal(np.asarray(out_cat[t1:]), np.asarray(out_fresh))

    # Even a NaN carry must be cleanly wiped when prev_done=True.
    nan_carry = jnp.full((batch_size, hidden_size), jnp.nan, dtype=jnp.float32)
    done_first = jnp.zeros((t2, batch_size), dtype=jnp.bool_).at[0, :].set(True)
    _, out_from_nan = gru_scan(cell.apply, params, nan_carry, x2, done_first)
    np.testing.assert_array_equal(np.asarray(out_from_nan), np.asarray(out_fresh))


def test_shuffle_trajectory_chunks_preserves_temporal_order() -> None:
    t_len, b_size = 8, 4
    # Encode (env_id, time_idx) into each element so order is checkable.
    t_ids = jnp.arange(t_len)[:, None] * jnp.ones((1, b_size), dtype=jnp.int32)
    b_ids = jnp.ones((t_len, 1), dtype=jnp.int32) * jnp.arange(b_size)[None, :]
    batch = {"t": t_ids, "b": b_ids}

    chunks = shuffle_trajectory_chunks(jax.random.PRNGKey(21), batch, chunk_len=4, num_minibatches=2)
    assert chunks["t"].shape == (2, 4, 4)
    assert chunks["b"].shape == (2, 4, 4)

    for mb in range(2):
        for col in range(4):
            seq_t = np.asarray(chunks["t"][mb, :, col])
            seq_b = np.asarray(chunks["b"][mb, :, col])
            assert np.all(np.diff(seq_t) == 1)
            assert seq_t[0] in (0, 4)
            assert np.all(seq_b == seq_b[0])


def test_pfsp_weights_and_sample() -> None:
    wr = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float32)

    w_hard = pfsp_weights(wr, mode="hard", exponent=2.0, min_prob=0.02)
    assert float(jnp.sum(w_hard)) == pytest.approx(1.0, abs=1e-6)
    assert int(jnp.argmax(w_hard)) == 0
    assert bool(jnp.all(w_hard >= 0.02 - 1e-7))

    w_var = pfsp_weights(wr, mode="var", min_prob=0.02)
    assert float(jnp.sum(w_var)) == pytest.approx(1.0, abs=1e-6)
    assert int(jnp.argmax(w_var)) == 2
    assert bool(jnp.all(w_var >= 0.02 - 1e-7))

    # Degenerate all-won hard mode falls back cleanly to uniform.
    w_all_one = pfsp_weights(jnp.ones((4,), dtype=jnp.float32), mode="hard", min_prob=0.01)
    np.testing.assert_allclose(np.asarray(w_all_one), np.full((4,), 0.25), atol=1e-6)

    samples = pfsp_sample(jax.random.PRNGKey(0), wr, mode="hard", shape=(64,))
    assert samples.shape == (64,)
    assert bool(jnp.all((samples >= 0) & (samples < wr.shape[0])))


def test_her_relabel_outcome_only_and_respects_boundaries() -> None:
    # Two episodes inside Env 0: [0, 1, 2] (done at 2) and [3, 4] (done at 4).
    achieved = jnp.array(
        [
            [[0.0, 0.0]],
            [[1.0, 0.0]],
            [[2.0, 0.0]],
            [[10.0, 0.0]],
            [[11.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    desired = jnp.full_like(achieved, 99.0)
    rewards = jnp.zeros((5, 1), dtype=jnp.float32)
    dones = jnp.array([[False], [False], [True], [False], [True]])

    new_goals_final, new_rewards_final, mask_final = her_relabel(
        jax.random.PRNGKey(0),
        achieved,
        desired,
        rewards,
        dones,
        strategy="final",
        relabel_prob=1.0,
    )
    assert bool(jnp.all(mask_final))
    # Episode 1 steps get [2, 0]; Episode 2 steps get [11, 0].
    expected_goals = np.array([[[2.0, 0.0]], [[2.0, 0.0]], [[2.0, 0.0]], [[11.0, 0.0]], [[11.0, 0.0]]])
    np.testing.assert_array_equal(np.asarray(new_goals_final), expected_goals)
    # Strictly binary outcome-only rewards: only achieved terminal steps get 1.0.
    expected_rewards = np.array([[0.0], [0.0], [1.0], [0.0], [1.0]])
    np.testing.assert_array_equal(np.asarray(new_rewards_final), expected_rewards)

    # Future strategy never crosses episode boundaries and only yields binary {0, 1}.
    new_goals_fut, new_rewards_fut, mask_fut = her_relabel(
        jax.random.PRNGKey(7),
        achieved,
        desired,
        rewards,
        dones,
        strategy="future",
        relabel_prob=1.0,
    )
    assert bool(jnp.all(mask_fut))
    assert np.all(np.isin(np.asarray(new_rewards_fut), [0.0, 1.0]))
    assert bool(jnp.all(new_goals_fut[:3, 0, 0] <= 2.0))
    assert bool(jnp.all(new_goals_fut[3:, 0, 0] >= 10.0))

    # Custom predicate is supported without touching Euclidean distance.
    _, rew_custom, _ = her_relabel(
        jax.random.PRNGKey(1),
        achieved,
        desired,
        rewards,
        dones,
        strategy="final",
        relabel_prob=1.0,
        achieved_fn=lambda a, g: jnp.all(a >= g, axis=-1),
    )
    np.testing.assert_array_equal(np.asarray(rew_custom), expected_rewards)
