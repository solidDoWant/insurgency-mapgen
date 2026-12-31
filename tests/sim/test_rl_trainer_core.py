"""Gate tests for the pure-JAX contract-compliant recurrent PPO trainer core."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    StepOut,
    SyntheticGridEnv,
    make_step_out,
    rollout_scan,
)
from mapgen.sim.rl_dist import beta_log_prob, tanh_gaussian_log_prob
from mapgen.sim.rl_norm import popart_denormalize, popart_update
from mapgen.sim.rl_trainer_core import (
    RecurrentActorCritic,
    RecurrentPolicyState,
    TrainerConfig,
    TrainState,
    _ppo_chunk_loss,
    _prepare_rollout_chunks,
    _reset_recurrent_state,
    apply_her_outcome_relabel,
    init_train_state,
    make_rollout_fn,
    make_train_step,
    pfsp_select_opponent,
)


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    """Recursively collect all JAX primitive names from a ClosedJaxpr and its subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitive_names(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitive_names(item))
    return names


def _make_continuous_env(
    batch_size: int,
    action_dim: int,
    *,
    low: float,
    high: float,
    max_steps: int = 8,
) -> tuple[EnvSpec, Any, Any, jax.Array]:
    """Build a minimal pure-JAX continuous-action environment conforming to EnvSpec."""
    obs_dim = 4
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32, low=-2.0, high=2.0),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=low, high=high),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=max_steps,
    )
    target = jnp.full((action_dim,), 0.5 * (low + high), dtype=jnp.float32)

    def reset_fn(key: PRNGKey, params: jax.Array) -> tuple[jax.Array, jax.Array]:
        del params
        obs = jax.random.uniform(key, (batch_size, obs_dim), minval=-0.5, maxval=0.5, dtype=jnp.float32)
        state = jnp.zeros((batch_size,), dtype=jnp.int32)
        return state, obs

    def step_fn(key: PRNGKey, state: jax.Array, action: jax.Array, params: jax.Array) -> tuple[jax.Array, StepOut]:
        del params
        next_step = state + jnp.int32(1)
        dist_sq = jnp.sum(jnp.square(action - target), axis=-1)
        reward = -dist_sq
        terminated = jnp.zeros((batch_size,), dtype=jnp.bool_)
        truncated = next_step >= jnp.int32(max_steps)
        noise = jax.random.normal(key, (batch_size, obs_dim), dtype=jnp.float32) * 0.1
        obs = jnp.clip(noise, -2.0, 2.0)
        return next_step, make_step_out(obs=obs, reward=reward, terminated=terminated, truncated=truncated)

    return spec, reset_fn, step_fn, jnp.zeros((), dtype=jnp.float32)


def _assert_distinct_buffers(state: TrainState) -> None:
    """Assert that every JAX array leaf in ``TrainState`` owns a distinct device buffer."""
    leaves = [leaf for leaf in jax.tree.leaves(state) if isinstance(leaf, jax.Array)]
    ptrs = [leaf.unsafe_buffer_pointer() for leaf in leaves]
    assert len(ptrs) == len(set(ptrs)), "Found aliased device buffers across TrainState leaves"


def test_donated_train_step_kl_early_stop_and_distinct_buffers() -> None:
    env = SyntheticGridEnv(batch_size=8, grid_size=4, max_episode_steps=10)
    params = env.default_params()
    config = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        value_mode="popart",
        action_dist="tanh_gaussian",
        num_minibatches=4,
        num_epochs=6,
        target_kl=1e-6,
        learning_rate=5e-3,
    )
    state = init_train_state(jax.random.key(0), env.spec, env.reset, params, config)
    _assert_distinct_buffers(state)

    orig_leaves = [leaf for leaf in jax.tree.leaves(state) if isinstance(leaf, jax.Array)]
    train_step = make_train_step(env.spec, env.step, env.reset, params, config)

    state_1, metrics_1 = train_step(jax.random.key(1), state)
    assert all(leaf.is_deleted() for leaf in orig_leaves)
    _assert_distinct_buffers(state_1)
    assert int(state_1.step) == 1
    assert float(metrics_1["epochs_run"]) == 1.0
    assert all(bool(jnp.isfinite(v)) for v in metrics_1.values())

    # Second sequential donated step also succeeds without double-donation or aliasing errors.
    prev_leaves = [leaf for leaf in jax.tree.leaves(state_1) if isinstance(leaf, jax.Array)]
    state_2, metrics_2 = train_step(jax.random.key(2), state_1)
    assert all(leaf.is_deleted() for leaf in prev_leaves)
    _assert_distinct_buffers(state_2)
    assert int(state_2.step) == 2
    assert all(bool(jnp.isfinite(v)) for v in metrics_2.values())

    # Raw (non-auto-reset) step_fn wrapped via auto_reset=True works cleanly too.
    raw_step_fn = make_train_step(env.spec, env.step_raw, env.reset, params, config, auto_reset=True)
    state_raw = init_train_state(jax.random.key(3), env.spec, env.reset, params, config)
    state_raw_1, metrics_raw = raw_step_fn(jax.random.key(4), state_raw)
    assert int(state_raw_1.step) == 1
    assert all(bool(jnp.isfinite(v)) for v in metrics_raw.values())

    # Standalone donated rollout wrapper matches contract.
    rollout_fn = make_rollout_fn(env.spec, env.step, env.reset, config)
    state_r = init_train_state(jax.random.key(5), env.spec, env.reset, params, config)
    carry_leaves = [leaf for leaf in jax.tree.leaves(state_r.carry) if isinstance(leaf, jax.Array)]
    next_carry, traj = rollout_fn(
        jax.random.key(6),
        state_r.carry,
        (state_r.params, state_r.obs_stats, state_r.popart_state),
        params,
    )
    assert all(leaf.is_deleted() for leaf in carry_leaves)
    assert traj.obs.shape == (config.horizon, env.batch_size, 6)
    assert next_carry.obs.shape == (env.batch_size, 6)


def test_recurrent_gru_resets_cleanly_at_done_boundaries() -> None:
    env = SyntheticGridEnv(batch_size=4, grid_size=4, max_episode_steps=3)
    config = TrainerConfig(horizon=8, hidden_dim=12, value_mode="popart", use_obs_norm=False)
    model = RecurrentActorCritic.from_spec(env.spec, config)
    params = model.init_params(jax.random.key(10))

    t1, t2 = 4, 5
    k_o1, k_o2, k_a = jax.random.split(jax.random.key(11), 3)
    obs1 = jax.random.normal(k_o1, (t1, 4, 6), dtype=jnp.float32)
    obs2 = jax.random.normal(k_o2, (t2, 4, 6), dtype=jnp.float32)
    obs_cat = jnp.concatenate([obs1, obs2], axis=0)
    actions = jax.random.randint(k_a, (t1 + t2, 4), minval=0, maxval=5, dtype=jnp.int32)
    done_cat = jnp.zeros((t1 + t2, 4), dtype=jnp.bool_).at[t1, :].set(True)

    lp_cat, v_cat, ent_cat = model.eval_sequence(params, jnp.zeros((4, 12), jnp.float32), obs_cat, actions, done_cat)
    lp_fresh, v_fresh, ent_fresh = model.eval_sequence(
        params,
        jnp.zeros((4, 12), jnp.float32),
        obs2,
        actions[t1:],
        jnp.zeros((t2, 4), dtype=jnp.bool_),
    )
    np.testing.assert_allclose(np.asarray(lp_cat[t1:]), np.asarray(lp_fresh), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(v_cat[t1:]), np.asarray(v_fresh), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(ent_cat[t1:]), np.asarray(ent_fresh), rtol=1e-6, atol=1e-6)

    # Even a NaN carry entering a reset boundary must be wiped cleanly without NaNs.
    nan_hidden = jnp.full((4, 12), jnp.nan, dtype=jnp.float32)
    done_first = jnp.zeros((t2, 4), dtype=jnp.bool_).at[0, :].set(True)
    lp_nan, v_nan, ent_nan = model.eval_sequence(params, nan_hidden, obs2, actions[t1:], done_first)
    assert bool(jnp.all(jnp.isfinite(lp_nan)))
    assert bool(jnp.all(jnp.isfinite(v_nan)))
    assert bool(jnp.all(jnp.isfinite(ent_nan)))
    np.testing.assert_allclose(np.asarray(lp_nan), np.asarray(lp_fresh), rtol=1e-6, atol=1e-6)

    # Verify rollout step also clears a NaN hidden state when prev_done is True.
    state = init_train_state(jax.random.key(12), env.spec, env.reset, env.default_params(), config)
    dirty_ps = RecurrentPolicyState(hidden=nan_hidden, prev_done=jnp.ones((4,), dtype=jnp.bool_))
    _, next_ps, aux = model.step(
        jax.random.key(13),
        (params, state.obs_stats, state.popart_state),
        dirty_ps,
        state.carry.obs,
    )
    assert bool(jnp.all(jnp.isfinite(next_ps.hidden)))
    assert bool(jnp.all(jnp.isfinite(aux["value"])))
    assert bool(jnp.all(jnp.isfinite(aux["log_prob"])))


@pytest.mark.parametrize("value_mode", ["popart", "symlog"])
def test_value_modes_finite_and_preserve_outputs_under_scale_shifts(value_mode: str) -> None:
    env = SyntheticGridEnv(
        batch_size=8,
        grid_size=4,
        max_episode_steps=10,
        goal_reward=1000.0,
        step_penalty=-10.0,
    )
    params = env.default_params()
    config = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        value_mode="popart" if value_mode == "popart" else "symlog",
        num_minibatches=4,
        num_epochs=2,
        target_kl=None,
        twohot_bins=65,
        learning_rate=1e-3,
    )
    state = init_train_state(jax.random.key(20), env.spec, env.reset, params, config)
    train_step = make_train_step(env.spec, env.step, env.reset, params, config)

    for step_idx in range(3):
        state, metrics = train_step(jax.random.key(21 + step_idx), state)
        assert all(bool(jnp.isfinite(v)) for v in metrics.values())
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(state.params))

    if value_mode == "popart":
        model = RecurrentActorCritic.from_spec(env.spec, config)
        sample_feat = jax.random.normal(jax.random.key(30), (16, config.hidden_dim), dtype=jnp.float32)
        raw_before = (sample_feat @ state.params.v_w + state.params.v_b).squeeze(-1)
        pred_before = model.decode_value(raw_before, state.popart_state)

        shifted_targets = jax.random.normal(jax.random.key(31), (64,), dtype=jnp.float32) * 500.0 + 10000.0
        new_pa, new_vw, new_vb = popart_update(
            state.popart_state,
            state.params.v_w,
            state.params.v_b,
            shifted_targets,
        )
        raw_after = (sample_feat @ new_vw + new_vb).squeeze(-1)
        pred_after = popart_denormalize(raw_after, new_pa)
        np.testing.assert_allclose(np.asarray(pred_after), np.asarray(pred_before), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("action_dist", ["tanh_gaussian", "beta"])
def test_bounded_continuous_action_distributions_and_log_prob_accuracy(action_dist: str) -> None:
    low, high = (-1.0, 1.0) if action_dist == "tanh_gaussian" else (0.0, 1.0)
    spec, reset_fn, step_fn, env_params = _make_continuous_env(batch_size=8, action_dim=1, low=low, high=high)
    config = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        action_dist="tanh_gaussian" if action_dist == "tanh_gaussian" else "beta",
        value_mode="popart",
        num_minibatches=4,
        num_epochs=2,
        target_kl=None,
        learning_rate=1e-3,
        use_obs_norm=False,
    )
    model = RecurrentActorCritic.from_spec(spec, config)
    params = model.init_params(jax.random.key(40))
    state = init_train_state(jax.random.key(41), spec, reset_fn, env_params, config)

    # Check exact agreement with rl_dist and numerical density normalization integral ~= 1.
    grid_lo, grid_hi = (-0.999, 0.999) if action_dist == "tanh_gaussian" else (1e-4, 1.0 - 1e-4)
    grid = jnp.linspace(grid_lo, grid_hi, 10001, dtype=jnp.float32)
    obs_one = state.carry.obs[:1]
    h_zero = jnp.zeros((1, config.hidden_dim), dtype=jnp.float32)
    d_zero = jnp.zeros((1,), dtype=jnp.bool_)

    lps = jax.vmap(
        lambda a: model.eval_sequence(
            params,
            h_zero,
            obs_one[None, ...],
            a.reshape((1, 1, 1)),
            d_zero[None, ...],
        )[0][0, 0]
    )(grid)
    assert bool(jnp.all(jnp.isfinite(lps)))
    integral = float(np.trapezoid(np.exp(np.asarray(lps)), np.asarray(grid)))
    assert integral == pytest.approx(1.0, abs=3e-3)

    # Finite-difference check on a single interior point against direct rl_dist log-prob.
    encoded = model.encode(params, obs_one)
    _, feat = model.gru_step(params.gru, h_zero, encoded, d_zero)
    pi_raw = feat @ params.pi_w + params.pi_b
    test_action = jnp.array([[[0.25]]], dtype=jnp.float32)
    got_lp, _, _ = model.eval_sequence(params, h_zero, obs_one[None, ...], test_action, d_zero[None, ...])
    if action_dist == "tanh_gaussian":
        assert params.pi_log_std is not None
        ref_lp = tanh_gaussian_log_prob(pi_raw, params.pi_log_std[None, :], test_action[0])
    else:
        alpha_raw, beta_raw = jnp.split(pi_raw, 2, axis=-1)
        ref_lp = beta_log_prob(jax.nn.softplus(alpha_raw) + 1.0, jax.nn.softplus(beta_raw) + 1.0, test_action[0])
    np.testing.assert_allclose(np.asarray(got_lp[0]), np.asarray(ref_lp), rtol=1e-6, atol=1e-6)

    # Full donated train step works end-to-end on continuous actions.
    train_step = make_train_step(spec, step_fn, reset_fn, env_params, config, auto_reset=True)
    next_state, metrics = train_step(jax.random.key(42), state)
    assert int(next_state.step) == 1
    assert all(bool(jnp.isfinite(v)) for v in metrics.values())


def test_bf16_smoke_training_improves_return_and_keeps_fp32_masters() -> None:
    env = SyntheticGridEnv(
        batch_size=32,
        grid_size=3,
        max_episode_steps=12,
        goal_reward=1.0,
        step_penalty=-0.05,
        slip_prob=0.0,
    )
    params = env.default_params()
    config = TrainerConfig(
        horizon=16,
        hidden_dim=32,
        value_mode="popart",
        action_dist="tanh_gaussian",
        use_bf16=True,
        num_minibatches=4,
        num_epochs=4,
        target_kl=0.03,
        ent_coef=0.01,
        learning_rate=5e-3,
        use_obs_norm=True,
    )
    state = init_train_state(jax.random.key(100), env.spec, env.reset, params, config)
    train_step = make_train_step(env.spec, env.step, env.reset, params, config)

    early_rewards: list[float] = []
    late_rewards: list[float] = []
    num_updates = 24
    for i in range(num_updates):
        state, metrics = train_step(jax.random.key(101 + i), state)
        assert all(bool(jnp.isfinite(v)) for v in metrics.values())
        if i < 2:
            early_rewards.append(float(metrics["mean_reward"]))
        if i >= num_updates - 4:
            late_rewards.append(float(metrics["mean_reward"]))

    # Master weights and optimizer floating leaves remain strictly float32.
    param_floats = [
        x for x in jax.tree.leaves(state.params) if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
    ]
    assert param_floats
    assert all(x.dtype == jnp.float32 for x in param_floats)
    opt_floats = [
        x
        for x in jax.tree.leaves(state.opt_state)
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
    ]
    assert opt_floats
    assert all(x.dtype == jnp.float32 for x in opt_floats)
    assert float(np.mean(late_rewards)) > float(np.mean(early_rewards)) + 0.05


def test_zero_host_callbacks_in_jaxpr_and_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    env = SyntheticGridEnv(batch_size=4, grid_size=4, max_episode_steps=8)
    params = env.default_params()
    config = TrainerConfig(
        horizon=4,
        hidden_dim=12,
        value_mode="popart",
        action_dist="tanh_gaussian",
        use_bf16=False,
        num_minibatches=2,
        num_epochs=2,
    )
    state = init_train_state(jax.random.key(200), env.spec, env.reset, params, config)
    train_step = make_train_step(env.spec, env.step, env.reset, params, config)

    forbidden = {"io_callback", "pure_callback", "debug_callback", "host_callback", "outside_call"}
    closed_jaxpr = jax.make_jaxpr(train_step)(jax.random.key(201), state)
    found = _collect_primitive_names(closed_jaxpr) & forbidden
    assert not found, f"Unexpected host callback primitives in train_step jaxpr: {found}"

    def _forbid_device_get(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("device_get must not be called inside train_step")

    monkeypatch.setattr(jax, "device_get", _forbid_device_get)
    next_state, metrics = train_step(jax.random.key(202), state)
    jax.block_until_ready((next_state, metrics))
    assert int(next_state.step) == 1


def test_league_and_her_helper_wrappers() -> None:
    win_rates = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
    idx, weights = pfsp_select_opponent(jax.random.key(0), win_rates, mode="hard")
    assert idx.shape == ()
    assert float(jnp.sum(weights)) == pytest.approx(1.0, abs=1e-6)
    assert int(jnp.argmax(weights)) == 0

    achieved = jnp.array([[[0.0, 0.0]], [[1.0, 0.0]], [[2.0, 0.0]]], dtype=jnp.float32)
    desired = jnp.full_like(achieved, 9.0)
    rewards = jnp.zeros((3, 1), dtype=jnp.float32)
    reset_mask = jnp.array([[False], [False], [True]])
    new_goals, new_rewards, relabeled = apply_her_outcome_relabel(
        jax.random.key(1),
        achieved,
        desired,
        rewards,
        reset_mask,
        strategy="final",
        relabel_prob=1.0,
    )
    assert bool(jnp.all(relabeled))
    np.testing.assert_array_equal(np.asarray(new_goals[:, 0]), np.tile(np.array([[2.0, 0.0]]), (3, 1)))
    np.testing.assert_array_equal(np.asarray(new_rewards[:, 0]), np.array([0.0, 0.0, 1.0]))


def test_ppo_loss_mask_parity_when_own_c4_is_active() -> None:
    """PPO loss uses the exact sampling-time categorical mask when active own C4 blocks a second C4."""
    # Hybrid action space: 2 continuous + 1 binary + 9-way ordnance categorical (indices 3..12).
    # Observation has 8 stock entries (indices 0..7 -> ordnance kinds 1..8), all positive (including C4=kind 5).
    batch_size = 4
    obs_dim = 8
    act_dim = 12
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(act_dim,), dtype=jnp.float32),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=16,
    )
    config = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        action_dist="hybrid_bernoulli",
        binary_action_indices=(2,),
        categorical_action_slices=((3, 12),),
        categorical_mask_obs_indices=((0, 1, 2, 3, 4, 5, 6, 7),),
        use_obs_norm=False,
        num_minibatches=1,
        num_epochs=1,
    )
    model = RecurrentActorCritic.from_spec(spec, config)

    # Dummy env whose obs reports stock > 0 for all 8 kinds (including C4 at kind 5), while
    # the environment state has an active planted C4 so the true sampling mask blocks kind 5.
    c4_kind = 5
    stock_obs = jnp.ones((batch_size, obs_dim), dtype=jnp.float32)
    env_mask_with_active_c4 = jnp.ones((batch_size, 9), dtype=jnp.bool_).at[:, c4_kind].set(False)

    def _reset(key: jax.Array, params: Any) -> tuple[jax.Array, jax.Array]:
        del key, params
        return jnp.ones((batch_size,), dtype=jnp.bool_), stock_obs

    def _step(key: jax.Array, state: jax.Array, action: jax.Array, params: Any) -> tuple[jax.Array, StepOut]:
        del key, action, params
        zeros_f = jnp.zeros((batch_size,), dtype=jnp.float32)
        zeros_b = jnp.zeros((batch_size,), dtype=jnp.bool_)
        return state, StepOut(
            obs=stock_obs,
            reward=zeros_f,
            terminated=zeros_b,
            truncated=zeros_b,
            reset_mask=zeros_b,
            info={},
        )

    def _policy_kwargs(env_state: jax.Array) -> dict[str, Any]:
        # Active own C4 in env_state blocks C4 (index 5) even though obs stock > 0.
        mask = jnp.where(env_state[:, None], env_mask_with_active_c4, jnp.ones((batch_size, 9), dtype=jnp.bool_))
        return {"categorical_masks": (mask,)}

    state = init_train_state(jax.random.key(301), spec, _reset, None, config)
    bundle = (state.params, state.obs_stats, state.popart_state)
    _, traj = rollout_scan(
        jax.random.key(302),
        state.carry,
        bundle,
        None,
        step_fn=_step,
        policy_fn=model.step,
        horizon=config.horizon,
        reset_policy_state_fn=_reset_recurrent_state,
        policy_kwargs_fn=_policy_kwargs,
    )

    # 1. Sampling stored the exact mask in policy_aux and never selected C4 (index 5).
    assert "cat_mask" in traj.policy_aux
    assert not bool(jnp.any(traj.policy_aux["cat_mask"][..., c4_kind]))
    sampled_cat = jnp.argmax(traj.action[..., 3:12], axis=-1)
    assert not bool(jnp.any(sampled_cat == c4_kind))

    # 2. PPO chunks use the stored sampling-time mask, so at initial params new_lp == old_lp (ratio == 1.0, kl == 0.0).
    chunks, p_ppo, _, _, _, _ = _prepare_rollout_chunks(state, traj, traj.reward, model=model, config=config)
    assert chunks.cat_mask is not None
    assert not bool(jnp.any(chunks.cat_mask[..., c4_kind]))
    _, (_, _, _, approx_kl, clip_frac) = _ppo_chunk_loss(p_ppo, chunks, model, config.ppo_hyperparams())
    np.testing.assert_allclose(float(approx_kl), 0.0, atol=1e-6)
    np.testing.assert_allclose(float(clip_frac), 0.0, atol=1e-6)

    # 3. Contrast: stock-only mask from raw obs allows C4 and would skew log_prob / approx_kl > 0.
    stock_only_mask = model._categorical_masks_from_raw_obs(traj.obs)[0]
    assert stock_only_mask is not None
    assert bool(jnp.all(stock_only_mask[..., c4_kind]))
    mismatched_chunks = chunks._replace(cat_mask=stock_only_mask)
    _, (_, _, _, mismatched_kl, _) = _ppo_chunk_loss(p_ppo, mismatched_chunks, model, config.ppo_hyperparams())
    assert float(mismatched_kl) > 1e-4


def test_bf16_rollout_buffer_dtypes_and_finite_updates() -> None:
    """use_bf16=True stores rollout obs and PPO chunk obs in bfloat16 while keeping PPO/GAE stats in float32."""
    env = SyntheticGridEnv(batch_size=4, grid_size=4, max_episode_steps=8, auto_reset=True)
    params = env.default_params()
    config = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        value_mode="popart",
        action_dist="tanh_gaussian",
        use_bf16=True,
        num_minibatches=2,
        num_epochs=2,
    )
    model = RecurrentActorCritic.from_spec(env.spec, config)
    state = init_train_state(jax.random.key(400), env.spec, env.reset, params, config)
    bundle = (state.params, state.obs_stats, state.popart_state)

    final_carry, traj = rollout_scan(
        jax.random.key(401),
        state.carry,
        bundle,
        params,
        step_fn=env.step,
        policy_fn=model.step,
        horizon=config.horizon,
        reset_policy_state_fn=_reset_recurrent_state,
        obs_dtype=jnp.bfloat16,
    )
    assert final_carry.obs.dtype == jnp.float32
    assert traj.obs.dtype == jnp.bfloat16
    assert "final_obs" in traj.info
    assert traj.info["final_obs"].dtype == jnp.bfloat16
    assert traj.reward.dtype == jnp.float32
    assert traj.policy_aux["log_prob"].dtype == jnp.float32
    assert traj.policy_aux["value"].dtype == jnp.float32

    chunks, _, _, returns, old_v, _ = _prepare_rollout_chunks(state, traj, traj.reward, model=model, config=config)
    assert chunks.obs.dtype == jnp.bfloat16
    assert chunks.old_log_prob.dtype == jnp.float32
    assert chunks.old_value.dtype == jnp.float32
    assert chunks.advantage.dtype == jnp.float32
    assert chunks.returns.dtype == jnp.float32
    assert returns.dtype == jnp.float32
    assert old_v.dtype == jnp.float32

    train_step = make_train_step(env.spec, env.step, env.reset, params, config)
    next_state, metrics = train_step(jax.random.key(402), state)
    assert int(next_state.step) == 1
    for leaf in jax.tree.leaves(next_state.params):
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            assert leaf.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(leaf)))
    for k, v in metrics.items():
        assert bool(jnp.isfinite(v)), f"non-finite metric {k}: {v}"
