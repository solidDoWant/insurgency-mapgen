"""Unit tests for pre-tanh action-mean hinge regularization and synthetic directive dropout."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import default_training_map_spec
from mapgen.sim.core.adapters import make_level0_env_from_map_spec
from mapgen.sim.core.hierarchy_directives import (
    L1_DIRECTIVE_DIM,
    L1Directive,
    _apply_directive_dropout,
    project_l1_directive_obs,
    wrap_level0_env_with_synthetic_directives,
)
from mapgen.sim.core.train_runner_config import CoreTrainConfig
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_trainer_core import (
    RecurrentActorCritic,
    TrainerConfig,
    _ppo_chunk_loss,
    _TrajectoryChunks,
)


def _make_chunk(
    *,
    action_dim: int,
    hidden_dim: int,
    t_len: int = 3,
    batch_size: int = 4,
    obs_dim: int = 4,
) -> _TrajectoryChunks:
    obs = jnp.zeros((t_len, batch_size, obs_dim), dtype=jnp.float32)
    raw_u = jnp.zeros((t_len, batch_size, action_dim), dtype=jnp.float32)
    act = jnp.zeros((t_len, batch_size, action_dim), dtype=jnp.float32)
    old_lp = jnp.zeros((t_len, batch_size), dtype=jnp.float32)
    old_v = jnp.zeros((t_len, batch_size), dtype=jnp.float32)
    adv = jnp.ones((t_len, batch_size), dtype=jnp.float32)
    ret = jnp.zeros((t_len, batch_size), dtype=jnp.float32)
    h_in = jnp.zeros((t_len, batch_size, hidden_dim), dtype=jnp.float32)
    p_done = jnp.zeros((t_len, batch_size), dtype=jnp.bool_)
    valid_mask = jnp.ones((t_len, batch_size), dtype=jnp.bool_)
    return _TrajectoryChunks(obs, act, raw_u, old_lp, old_v, adv, ret, h_in, p_done, valid_mask)


def _load_train_l0_module() -> ModuleType:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train" / "train_l0.py"
    spec = importlib.util.spec_from_file_location("train_script_train_l0_hinge_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_action_mean_hinge_zero_within_limit_and_pulls_saturated_means_back() -> None:
    """Hinge penalty is exactly zero for |mu| <= limit and pulls |mu| > limit back toward limit."""
    action_dim = 4
    hidden_dim = 8
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(4,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=4,
        num_agents=1,
        max_episode_steps=8,
    )
    cfg_base = TrainerConfig(
        horizon=4,
        hidden_dim=hidden_dim,
        num_minibatches=1,
        num_epochs=1,
        action_dist="tanh_gaussian",
        action_mean_hinge_coef=0.0,
        action_mean_hinge_limit=2.0,
    )
    cfg_hinge = TrainerConfig(
        horizon=4,
        hidden_dim=hidden_dim,
        num_minibatches=1,
        num_epochs=1,
        action_dist="tanh_gaussian",
        action_mean_hinge_coef=0.5,
        action_mean_hinge_limit=2.0,
    )
    model_base = RecurrentActorCritic.from_spec(spec, cfg_base)
    model_hinge = RecurrentActorCritic.from_spec(spec, cfg_hinge)
    params = model_base.init_params(jax.random.PRNGKey(0))
    # Zero pi_w so pi_raw == pi_b identically for exact analytical verification.
    params = params._replace(pi_w=jnp.zeros_like(params.pi_w))
    chunk = _make_chunk(action_dim=action_dim, hidden_dim=hidden_dim)

    # Case 1: all pre-tanh means within [-2.0, 2.0] -> exact 0.0 extra loss and 0.0 grad difference.
    params_in = params._replace(pi_b=jnp.asarray([0.0, 1.5, -2.0, 2.0], dtype=jnp.float32))
    (loss_b0, _), grad_b0 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_in, chunk, model_base, cfg_base.ppo_hyperparams()
    )
    (loss_h0, _), grad_h0 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_in, chunk, model_hinge, cfg_hinge.ppo_hyperparams()
    )
    assert float(loss_h0 - loss_b0) == pytest.approx(0.0, abs=1e-7)
    np.testing.assert_allclose(np.asarray(grad_h0.pi_b - grad_b0.pi_b), np.zeros(action_dim), atol=1e-7)

    # Case 2: channels 0 (+3.0) and 1 (-3.5) exceed limit 2.0; channels 2 and 3 stay within limit.
    params_out = params._replace(pi_b=jnp.asarray([3.0, -3.5, 1.0, -1.5], dtype=jnp.float32))
    (loss_b1, _), grad_b1 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_out, chunk, model_base, cfg_base.ppo_hyperparams()
    )
    (loss_h1, _), grad_h1 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_out, chunk, model_hinge, cfg_hinge.ppo_hyperparams()
    )
    expected_extra = 0.5 * ((1.0**2 + 1.5**2) / float(action_dim))
    assert float(loss_h1 - loss_b1) == pytest.approx(expected_extra, rel=1e-6, abs=1e-6)

    grad_diff = np.asarray(grad_h1.pi_b - grad_b1.pi_b)
    # Positive gradient on +3.0 pulls it down toward +2.0; negative gradient on -3.5 pulls it up toward -2.0.
    assert grad_diff[0] > 0.0
    assert grad_diff[1] < 0.0
    np.testing.assert_allclose(grad_diff, np.asarray([0.25, -0.375, 0.0, 0.0], dtype=np.float32), atol=1e-6)


def test_action_mean_hinge_leaves_hybrid_bernoulli_binary_logits_untouched() -> None:
    """In hybrid_bernoulli mode, hinge penalty applies only to continuous channels and never to binary logits."""
    action_dim = 6
    binary_indices = (2, 4, 5)
    hidden_dim = 8
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(4,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=4,
        num_agents=1,
        max_episode_steps=8,
    )
    cfg_base = TrainerConfig(
        horizon=4,
        hidden_dim=hidden_dim,
        num_minibatches=1,
        num_epochs=1,
        action_dist="hybrid_bernoulli",
        binary_action_indices=binary_indices,
        action_mean_hinge_coef=0.0,
        action_mean_hinge_limit=2.0,
    )
    cfg_hinge = TrainerConfig(
        horizon=4,
        hidden_dim=hidden_dim,
        num_minibatches=1,
        num_epochs=1,
        action_dist="hybrid_bernoulli",
        binary_action_indices=binary_indices,
        action_mean_hinge_coef=0.5,
        action_mean_hinge_limit=2.0,
    )
    model_base = RecurrentActorCritic.from_spec(spec, cfg_base)
    model_hinge = RecurrentActorCritic.from_spec(spec, cfg_hinge)
    params = model_base.init_params(jax.random.PRNGKey(1))
    params = params._replace(pi_w=jnp.zeros_like(params.pi_w))
    chunk = _make_chunk(action_dim=action_dim, hidden_dim=hidden_dim)

    # Large binary logits (8.0, -9.0, 6.0) with in-range continuous means -> exact 0.0 extra loss & grad.
    params_bin_only = params._replace(pi_b=jnp.asarray([0.5, -1.0, 8.0, 1.5, -9.0, 6.0], dtype=jnp.float32))
    (loss_b0, _), grad_b0 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_bin_only, chunk, model_base, cfg_base.ppo_hyperparams()
    )
    (loss_h0, _), grad_h0 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_bin_only, chunk, model_hinge, cfg_hinge.ppo_hyperparams()
    )
    assert float(loss_h0 - loss_b0) == pytest.approx(0.0, abs=1e-7)
    np.testing.assert_allclose(np.asarray(grad_h0.pi_b - grad_b0.pi_b), np.zeros(action_dim), atol=1e-7)

    # Saturated continuous channels (0: +3.5, 3: -3.0) plus huge binary logits -> binary grads stay exactly 0.0.
    params_mixed = params._replace(pi_b=jnp.asarray([3.5, -1.0, 8.0, -3.0, -9.0, 6.0], dtype=jnp.float32))
    (loss_b1, _), grad_b1 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_mixed, chunk, model_base, cfg_base.ppo_hyperparams()
    )
    (loss_h1, _), grad_h1 = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(
        params_mixed, chunk, model_hinge, cfg_hinge.ppo_hyperparams()
    )
    expected_extra = 0.5 * ((1.5**2 + 1.0**2) / 3.0)
    assert float(loss_h1 - loss_b1) == pytest.approx(expected_extra, rel=1e-6, abs=1e-6)

    grad_diff = np.asarray(grad_h1.pi_b - grad_b1.pi_b)
    for b_idx in binary_indices:
        assert grad_diff[b_idx] == pytest.approx(0.0, abs=1e-7)
    assert grad_diff[0] > 0.0
    assert grad_diff[1] == pytest.approx(0.0, abs=1e-7)
    assert grad_diff[3] < 0.0


def test_core_train_config_wires_action_mean_hinge_to_trainer_config() -> None:
    """CoreTrainConfig defaults hinge coef to 0.0 and forwards custom values into TrainerConfig."""
    default_cfg = CoreTrainConfig()
    assert default_cfg.action_mean_hinge_coef == 0.0
    assert default_cfg.action_mean_hinge_limit == 2.0
    assert default_cfg.to_rl_trainer_config().action_mean_hinge_coef == 0.0

    custom_cfg = CoreTrainConfig(action_mean_hinge_coef=0.01, action_mean_hinge_limit=2.5)
    rl_cfg = custom_cfg.to_rl_trainer_config()
    assert rl_cfg.action_mean_hinge_coef == pytest.approx(0.01)
    assert rl_cfg.action_mean_hinge_limit == pytest.approx(2.5)
    hp = rl_cfg.ppo_hyperparams()
    assert hp.action_mean_hinge_coef == pytest.approx(0.01)
    assert hp.action_mean_hinge_limit == pytest.approx(2.5)


def test_synthetic_directive_dropout_drops_lanes_and_zeros_obs_channels() -> None:
    """Directive dropout drops ~25% of lanes at prob=0.25, zeroes obs channels, and keeps 100% active at 0.0."""
    batch_size = 1024
    num_agents = 4
    all_active = L1Directive(
        has_directive=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        target_xy=jnp.full((batch_size, num_agents, 2), 250.0, dtype=jnp.float32),
        watch_yaw=jnp.full((batch_size, num_agents), 45.0, dtype=jnp.float32),
        urgency=jnp.full((batch_size, num_agents), 0.75, dtype=jnp.float32),
        utility_intent=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        utility_kind=jnp.ones((batch_size, num_agents), dtype=jnp.int8),
    )

    # 0.0 keeps 100% of active directives untouched.
    kept_zero = _apply_directive_dropout(jax.random.key(10), all_active, 0.0)
    assert bool(jnp.all(kept_zero.has_directive))

    # 0.25 drops ~25% of lanes and keeps ~75% valid, with zeroed projected obs on dropped lanes.
    dropped_25 = _apply_directive_dropout(jax.random.key(11), all_active, 0.25)
    has_dir_lane = np.asarray(dropped_25.has_directive[:, 0])
    # Dropout is lane-uniform across agents.
    np.testing.assert_array_equal(
        np.asarray(dropped_25.has_directive),
        np.broadcast_to(has_dir_lane[:, None], (batch_size, num_agents)),
    )
    dropped_frac = float(np.mean(~has_dir_lane))
    assert 0.20 <= dropped_frac <= 0.30, f"Expected ~25% dropped lanes, got {dropped_frac:.3f}"

    # Verify wrapped L0 env applies dropout on reset and renewal and zeroes all 8 directive obs channels.
    map_spec = default_training_map_spec(num_agents=num_agents, num_rays=4, enable_rays=True)
    base_spec, base_reset, base_step = make_level0_env_from_map_spec(
        map_spec,
        batch_size=256,
        max_ticks=8,
        auto_reset=False,
        include_l1_directive=False,
    )
    _, reset_0, _ = wrap_level0_env_with_synthetic_directives(
        base_spec,
        base_reset,
        base_step,
        auto_reset=False,
        directive_dropout_prob=0.0,
    )
    _, reset_25, _ = wrap_level0_env_with_synthetic_directives(
        base_spec,
        base_reset,
        base_step,
        auto_reset=False,
        directive_dropout_prob=0.25,
    )
    _, reset_100, step_100 = wrap_level0_env_with_synthetic_directives(
        base_spec,
        base_reset,
        base_step,
        auto_reset=False,
        directive_renew_ticks=1,
        directive_dropout_prob=1.0,
    )

    state_0, _obs_0 = jax.jit(reset_0)(jax.random.key(20), map_spec.tables)
    state_25, obs_25 = jax.jit(reset_25)(jax.random.key(20), map_spec.tables)
    active_0 = float(np.mean(np.asarray(state_0.directive.has_directive[:, 0])))
    active_25 = float(np.mean(np.asarray(state_25.directive.has_directive[:, 0])))
    assert active_25 < active_0

    # Every inactive lane has all 8 trailing directive obs channels identically zero; active lanes have channel 0 == 1.
    dir_obs_25 = np.asarray(obs_25[:, -L1_DIRECTIVE_DIM:])
    inactive_mask = ~np.asarray(state_25.directive.has_directive[:, 0])
    active_mask = np.asarray(state_25.directive.has_directive[:, 0])
    assert np.any(inactive_mask)
    assert np.any(active_mask)
    np.testing.assert_array_equal(dir_obs_25[inactive_mask], np.zeros_like(dir_obs_25[inactive_mask]))
    np.testing.assert_allclose(dir_obs_25[active_mask, 0], 1.0, atol=1e-6)

    # Confirm project_l1_directive_obs also zeroes dropped lanes directly.
    proj = np.asarray(
        project_l1_directive_obs(
            dropped_25,
            state_0.sim_state.agents._replace(
                pos=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
                yaw=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            ),
        )
    )
    np.testing.assert_array_equal(proj[~has_dir_lane], np.zeros_like(proj[~has_dir_lane]))
    np.testing.assert_allclose(proj[has_dir_lane, :, 0], 1.0, atol=1e-6)

    # directive_dropout_prob=1.0 zeroes all lanes on reset AND on directive renewal tick.
    state_100, obs_100 = jax.jit(reset_100)(jax.random.key(21), map_spec.tables)
    assert not bool(jnp.any(state_100.directive.has_directive))
    np.testing.assert_array_equal(
        np.asarray(obs_100[:, -L1_DIRECTIVE_DIM:]),
        np.zeros((256, L1_DIRECTIVE_DIM), dtype=np.float32),
    )
    zero_act = jnp.zeros((256, int(base_spec.action_spec.shape[0])), dtype=jnp.float32)
    state_100_next, out_100_next = jax.jit(step_100)(jax.random.key(22), state_100, zero_act, map_spec.tables)
    assert not bool(jnp.any(state_100_next.directive.has_directive))
    np.testing.assert_array_equal(
        np.asarray(out_100_next.obs[:, -L1_DIRECTIVE_DIM:]),
        np.zeros((256, L1_DIRECTIVE_DIM), dtype=np.float32),
    )


def test_train_l0_defaults_for_hinge_coef_and_curriculum_directive_dropout() -> None:
    """train_l0.py sets action_mean_hinge_coef=0.01 and directive_dropout_prob=0.20 on passes 2..5 only."""
    train_l0 = _load_train_l0_module()
    args = train_l0.build_parser().parse_args(["--maps-dir", "/tmp/m", "--out-dir", "/tmp/o"])
    assert args.action_mean_hinge_coef == pytest.approx(0.01)

    curriculum = train_l0.DEFAULT_L0_CURRICULUM
    assert [stage.name for stage in curriculum] == ["sight_in", "ramp", "combat_mid", "combat_full", "polish"]
    assert curriculum[0].directive_dropout_prob == pytest.approx(0.0)
    for stage in curriculum[1:]:
        assert stage.directive_dropout_prob == pytest.approx(0.20)
