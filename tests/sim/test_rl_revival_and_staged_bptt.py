"""Unit tests for exact function-preserving live neuron revival and staged BPTT chunk schedules."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import optax
import pytest

from mapgen.sim.core.train_runner import CoreTrainConfig, default_training_map_spec, train_level0_core
from mapgen.sim.core.train_runner_config import (
    StagedBpttStage,
    parse_staged_bptt_chunks,
    resolve_staged_bptt_chunk_len,
    resolve_staged_bptt_schedule_for_passes,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_norm import init_running_stats
from mapgen.sim.rl_revival import measure_encoder_activity, revive_dormant_encoder_neurons
from mapgen.sim.rl_trainer_core import ActorCriticParams, RecurrentActorCritic, TrainerConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_script(name: str) -> Any:
    path = _REPO_ROOT / "scripts" / "train" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_revival_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_model_and_params(
    *,
    obs_dim: int = 24,
    action_dim: int = 6,
    hidden_dim: int = 16,
    enemy_set_k: int = 0,
    enemy_slot_dim: int = 0,
    seed: int = 7,
) -> tuple[RecurrentActorCritic, ActorCriticParams]:
    env_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        num_agents=1,
        max_episode_steps=32,
        batch_size=8,
    )
    cfg = TrainerConfig(
        horizon=16,
        hidden_dim=hidden_dim,
        action_dist="tanh_gaussian",
        use_obs_norm=True,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
    )
    model = RecurrentActorCritic.from_spec(env_spec, cfg)
    params = model.init_params(jax.random.key(seed))
    return model, params


def _gaussian_kl(mean_p: jax.Array, log_std_p: jax.Array, mean_q: jax.Array, log_std_q: jax.Array) -> jax.Array:
    """Analytical KL(P || Q) between diagonal Gaussians."""
    var_p = jnp.exp(2.0 * log_std_p)
    var_q = jnp.exp(2.0 * log_std_q)
    return jnp.sum(log_std_q - log_std_p + (var_p + jnp.square(mean_p - mean_q)) / (2.0 * var_q) - 0.5, axis=-1)


@pytest.mark.parametrize(
    ("enemy_set_k", "enemy_slot_dim"),
    [
        (0, 0),
        (3, 4),
    ],
)
def test_revive_dormant_encoder_neurons_exact_function_preservation_and_zero_kl(
    enemy_set_k: int,
    enemy_slot_dim: int,
) -> None:
    """Splitting active neurons into dead slots preserves encoder output and policy with zero KL jump."""
    obs_dim = 24
    hidden_dim = 16
    model, params = _make_model_and_params(
        obs_dim=obs_dim,
        hidden_dim=hidden_dim,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
        seed=11,
    )
    dead_indices = jnp.asarray([1, 5, 12], dtype=jnp.int32)
    params_before = params._replace(
        enc_w1=params.enc_w1.at[:, dead_indices].set(0.0),
        enc_b1=params.enc_b1.at[dead_indices].set(0.0),
    )

    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4, eps=1e-5))
    opt_state = optimizer.init(cast(optax.Params, params_before))
    obs_stats = init_running_stats((obs_dim,))
    obs_batch = jax.random.normal(jax.random.key(99), (32, obs_dim), dtype=jnp.float32)

    l1_act, l2_act = measure_encoder_activity(
        params_before,
        obs_stats,
        obs_batch,
        use_obs_norm=False,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
    )
    assert l1_act.shape == (hidden_dim,)
    assert l2_act.shape == (hidden_dim,)
    assert jnp.allclose(l1_act[dead_indices], 0.0, atol=1e-7)

    params_after, _new_opt_state, stats = revive_dormant_encoder_neurons(
        params_before,
        opt_state,
        l1_act,
        l2_act,
        dormant_threshold=0.01,
        max_revive_frac=0.25,
        jitter=0.0,
    )
    assert stats == {"revived_l1": 3, "dormant_l1": 3}

    # Layer-1 dead slots now carry active weights and produce non-zero activity.
    l1_act_after, _ = measure_encoder_activity(
        params_after,
        obs_stats,
        obs_batch,
        use_obs_norm=False,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
    )
    assert bool(jnp.all(l1_act_after[dead_indices] > 0.0))

    # Exact function preservation through encoder and policy head.
    enc_before = model.encode(params_before, obs_batch)
    enc_after = model.encode(params_after, obs_batch)
    assert jnp.allclose(enc_before, enc_after, atol=1e-6)

    hidden0 = jnp.zeros((obs_batch.shape[0], hidden_dim), dtype=jnp.float32)
    done0 = jnp.zeros((obs_batch.shape[0],), dtype=jnp.bool_)
    _, feat_before = model.gru_step(params_before.gru, hidden0, enc_before, done0)
    _, feat_after = model.gru_step(params_after.gru, hidden0, enc_after, done0)
    mean_before = feat_before @ params_before.pi_w + params_before.pi_b
    mean_after = feat_after @ params_after.pi_w + params_after.pi_b
    assert params_before.pi_log_std is not None
    assert params_after.pi_log_std is not None
    kl = _gaussian_kl(mean_before, params_before.pi_log_std, mean_after, params_after.pi_log_std)
    assert jnp.allclose(kl, 0.0, atol=1e-6)


def test_measure_encoder_activity_supports_rmsnorm_silu() -> None:
    """Optional RMSNorm + SiLU activation path returns finite non-negative activities."""
    _model, params = _make_model_and_params(obs_dim=16, hidden_dim=8, seed=3)
    obs_batch = jax.random.normal(jax.random.key(5), (12, 16), dtype=jnp.float32)
    l1_act, l2_act = measure_encoder_activity(
        params,
        None,
        obs_batch,
        use_obs_norm=False,
        use_encoder_rmsnorm_silu=True,
    )
    assert l1_act.shape == (8,)
    assert l2_act.shape == (8,)
    assert bool(jnp.all(jnp.isfinite(l1_act)))
    assert bool(jnp.all(jnp.isfinite(l2_act)))
    assert bool(jnp.all(l1_act >= 0.0))
    assert bool(jnp.all(l2_act >= 0.0))


def test_revive_resets_only_revived_optimizer_moments_and_breaks_symmetry_on_adam_step() -> None:
    """Revived dead slots get zeroed Adam/SGD moments while active slots stay untouched and diverge next step."""
    obs_dim = 16
    hidden_dim = 12
    model, params = _make_model_and_params(obs_dim=obs_dim, hidden_dim=hidden_dim, seed=21)
    dead_idx = 2
    params = params._replace(
        enc_w1=params.enc_w1.at[:, dead_idx].set(0.0),
        enc_b1=params.enc_b1.at[dead_idx].set(0.0),
    )

    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(1e-2, eps=1e-5))
    opt_state = optimizer.init(cast(optax.Params, params))

    # Populate non-zero Adam moments across all leaves via two dummy gradient updates.
    obs_batch = jax.random.normal(jax.random.key(77), (24, obs_dim), dtype=jnp.float32)
    for step_seed in (1, 2):
        target = jax.random.normal(jax.random.key(step_seed), (24, hidden_dim), dtype=jnp.float32)

        def _mse_loss(p: ActorCriticParams, tgt: jax.Array = target) -> jax.Array:
            return jnp.mean(jnp.square(model.encode(p, obs_batch) - tgt))

        grads = jax.grad(_mse_loss)(params)
        # Ensure dead slot also has a synthetic non-zero moment before revival to prove reset works.
        grads = grads._replace(
            enc_w1=grads.enc_w1.at[:, dead_idx].set(0.25),
            enc_b1=grads.enc_b1.at[dead_idx].set(0.25),
            enc_w2=grads.enc_w2.at[dead_idx, :].set(0.25),
        )
        updates, opt_state = optimizer.update(cast(optax.Updates, grads), opt_state, cast(optax.Params, params))
        params = cast(ActorCriticParams, optax.apply_updates(cast(optax.Params, params), updates))

    # Re-zero dead neuron so it is dormant at revival time.
    params = params._replace(
        enc_w1=params.enc_w1.at[:, dead_idx].set(0.0),
        enc_b1=params.enc_b1.at[dead_idx].set(0.0),
    )

    l1_act, l2_act = measure_encoder_activity(params, None, obs_batch, use_obs_norm=False)
    hot_idx = int(jnp.argmax(l1_act))
    assert hot_idx != dead_idx

    adam_before = cast(optax.ScaleByAdamState, cast(Any, opt_state)[1][0])
    mu_before = cast(ActorCriticParams, adam_before.mu)
    nu_before = cast(ActorCriticParams, adam_before.nu)
    assert float(jnp.max(jnp.abs(mu_before.enc_w1[:, dead_idx]))) > 0.0
    assert float(jnp.max(jnp.abs(nu_before.enc_w1[:, dead_idx]))) > 0.0

    revived_params, revived_opt_state, stats = revive_dormant_encoder_neurons(
        params,
        opt_state,
        l1_act,
        l2_act,
        dormant_threshold=0.01,
        max_revive_frac=0.25,
    )
    assert stats == {"revived_l1": 1, "dormant_l1": 1}

    adam_after = cast(optax.ScaleByAdamState, cast(Any, revived_opt_state)[1][0])
    mu_after = cast(ActorCriticParams, adam_after.mu)
    nu_after = cast(ActorCriticParams, adam_after.nu)

    # Dead slot moments are zeroed.
    assert jnp.allclose(mu_after.enc_w1[:, dead_idx], 0.0)
    assert jnp.allclose(mu_after.enc_b1[dead_idx], 0.0)
    assert jnp.allclose(mu_after.enc_w2[dead_idx, :], 0.0)
    assert jnp.allclose(nu_after.enc_w1[:, dead_idx], 0.0)
    assert jnp.allclose(nu_after.enc_b1[dead_idx], 0.0)
    assert jnp.allclose(nu_after.enc_w2[dead_idx, :], 0.0)

    # Non-revived slots (including hot_idx) keep their exact optimizer moments.
    keep_mask = jnp.arange(hidden_dim) != dead_idx
    assert jnp.array_equal(mu_after.enc_w1[:, keep_mask], mu_before.enc_w1[:, keep_mask])
    assert jnp.array_equal(mu_after.enc_b1[keep_mask], mu_before.enc_b1[keep_mask])
    assert jnp.array_equal(mu_after.enc_w2[keep_mask, :], mu_before.enc_w2[keep_mask, :])
    assert jnp.array_equal(nu_after.enc_w1[:, keep_mask], nu_before.enc_w1[:, keep_mask])

    # Immediately after revival, hot and dead have identical incoming weights.
    assert jnp.allclose(revived_params.enc_w1[:, dead_idx], revived_params.enc_w1[:, hot_idx])

    # One Adam step with a real gradient breaks symmetry because hot has non-zero moments while dead has zero moments.
    target = jax.random.normal(jax.random.key(303), (24, hidden_dim), dtype=jnp.float32)
    step_grads = jax.grad(lambda p: jnp.mean(jnp.square(model.encode(p, obs_batch) - target)))(revived_params)
    step_updates, _ = optimizer.update(
        cast(optax.Updates, step_grads), revived_opt_state, cast(optax.Params, revived_params)
    )
    next_params = cast(ActorCriticParams, optax.apply_updates(cast(optax.Params, revived_params), step_updates))
    diff = float(jnp.linalg.norm(next_params.enc_w1[:, dead_idx] - next_params.enc_w1[:, hot_idx]))
    assert diff > 1e-6


def test_revive_resets_sgd_momentum_trace_state() -> None:
    """Revival zeroes revived slots cleanly inside Optax TraceState (SGD with momentum)."""
    obs_dim = 16
    hidden_dim = 12
    model, params = _make_model_and_params(obs_dim=obs_dim, hidden_dim=hidden_dim, seed=29)
    dead_idx = 3
    params = params._replace(
        enc_w1=params.enc_w1.at[:, dead_idx].set(0.0),
        enc_b1=params.enc_b1.at[dead_idx].set(0.0),
    )
    obs_batch = jax.random.normal(jax.random.key(88), (16, obs_dim), dtype=jnp.float32)
    target = jax.random.normal(jax.random.key(89), (16, hidden_dim), dtype=jnp.float32)
    grads = jax.grad(lambda p: jnp.mean(jnp.square(model.encode(p, obs_batch) - target)))(params)
    grads = grads._replace(
        enc_w1=grads.enc_w1.at[:, dead_idx].set(0.5),
        enc_b1=grads.enc_b1.at[dead_idx].set(0.5),
        enc_w2=grads.enc_w2.at[dead_idx, :].set(0.5),
    )
    sgd = optax.sgd(1e-2, momentum=0.9)
    sgd_state = sgd.init(cast(optax.Params, params))
    _, sgd_state = sgd.update(cast(optax.Updates, grads), sgd_state, cast(optax.Params, params))
    l1_act, l2_act = measure_encoder_activity(params, None, obs_batch, use_obs_norm=False)
    _, revived_sgd_state, stats = revive_dormant_encoder_neurons(params, sgd_state, l1_act, l2_act)
    assert stats == {"revived_l1": 1, "dormant_l1": 1}
    trace_after = cast(ActorCriticParams, cast(optax.TraceState, cast(Any, revived_sgd_state)[0]).trace)
    assert jnp.allclose(trace_after.enc_w1[:, dead_idx], 0.0)
    assert jnp.allclose(trace_after.enc_b1[dead_idx], 0.0)
    assert jnp.allclose(trace_after.enc_w2[dead_idx, :], 0.0)


def test_revive_respects_max_revive_frac_and_optional_orthogonal_jitter() -> None:
    """max_revive_frac caps revivals per call and optional jitter is orthogonal to parent weights."""
    _model, params = _make_model_and_params(obs_dim=12, hidden_dim=8, seed=42)
    dead_indices = jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)
    params = params._replace(
        enc_w1=params.enc_w1.at[:, dead_indices].set(0.0),
        enc_b1=params.enc_b1.at[dead_indices].set(0.0),
    )
    opt_state = optax.adam(3e-4).init(cast(optax.Params, params))
    obs = jax.random.normal(jax.random.key(8), (16, 12), dtype=jnp.float32)
    l1_act, l2_act = measure_encoder_activity(params, None, obs, use_obs_norm=False)

    # 4 dormant units, but max_revive_frac=0.25 of hidden_dim=8 caps revivals to 2.
    new_params, _, stats = revive_dormant_encoder_neurons(
        params,
        opt_state,
        l1_act,
        l2_act,
        dormant_threshold=0.01,
        max_revive_frac=0.25,
        jitter=1e-2,
        key=jax.random.key(123),
    )
    assert stats == {"revived_l1": 2, "dormant_l1": 4}

    hot_idx = int(jnp.argmax(l1_act))
    parent = params.enc_w1[:, hot_idx]
    delta = new_params.enc_w1[:, 0] - parent
    assert float(jnp.abs(jnp.dot(delta, parent))) < 1e-5
    assert float(jnp.linalg.norm(delta)) == pytest.approx(1e-2 * float(jnp.linalg.norm(parent)), rel=1e-4)

    # All-zero activity returns unchanged without raising.
    zero_act = jnp.zeros((8,), dtype=jnp.float32)
    unchanged_params, _, zero_stats = revive_dormant_encoder_neurons(params, opt_state, zero_act, zero_act)
    assert zero_stats == {"revived_l1": 0, "dormant_l1": 0}
    assert unchanged_params is params


def test_staged_bptt_chunks_parse_and_resolve() -> None:
    """Staged BPTT schedules parse cleanly, normalize weights, and resolve per-pass chunk lengths."""
    assert parse_staged_bptt_chunks(None) == ()
    assert parse_staged_bptt_chunks("") == ()
    assert parse_staged_bptt_chunks("   ") == ()
    assert parse_staged_bptt_chunks("none") == ()
    assert parse_staged_bptt_chunks("NONE") == ()
    assert resolve_staged_bptt_chunk_len((), pass_index=0, total_passes=5, horizon=128) is None
    assert resolve_staged_bptt_schedule_for_passes(None, passes=3, horizons=[64, 64, 64]) == [None, None, None]

    stages = parse_staged_bptt_chunks("32:0.8,128:0.2")
    assert len(stages) == 2
    assert stages[0].chunk_len == 32
    assert stages[0].fraction == pytest.approx(0.8)
    assert stages[1].chunk_len == 128
    assert stages[1].fraction == pytest.approx(0.2)
    assert isinstance(stages[0], StagedBpttStage)
    resolved_5 = [resolve_staged_bptt_chunk_len(stages, pass_index=i, total_passes=5, horizon=128) for i in range(5)]
    assert resolved_5 == [32, 32, 32, 32, 128]

    # Unnormalized ratios normalize cleanly.
    ratio_schedule = resolve_staged_bptt_schedule_for_passes("16:3,64:1", passes=4, horizons=[64, 64, 64, 64])
    assert ratio_schedule == [16, 16, 16, 64]

    # Multi-stage schedule.
    multi = resolve_staged_bptt_schedule_for_passes("16:0.25,32:0.5,64:0.25", passes=4, horizons=[64, 64, 64, 64])
    assert multi == [16, 32, 32, 64]

    # Validation errors.
    with pytest.raises(ValueError, match="expected '<chunk_len>:<fraction>'"):
        parse_staged_bptt_chunks("32")
    with pytest.raises(ValueError, match="chunk_len must be >= 1"):
        parse_staged_bptt_chunks("0:0.5,64:0.5")
    with pytest.raises(ValueError, match=r"fraction must be finite and > 0\.0"):
        parse_staged_bptt_chunks("32:0.0,64:1.0")
    with pytest.raises(ValueError, match="must divide horizon"):
        resolve_staged_bptt_chunk_len(stages, pass_index=4, total_passes=5, horizon=64)


def test_train_scripts_dry_run_neuron_revival_and_staged_bptt_flags(tmp_path: Path) -> None:
    """L0, L1, and L2 scripts expose opt-in --neuron-revival-every and --staged-bptt-chunks with unchanged defaults."""
    train_l0 = _load_train_script("train_l0")
    train_l1 = _load_train_script("train_l1")
    train_l2 = _load_train_script("train_l2")

    # L0 defaults to staged BPTT 64:1.0 while leaving neuron revival disabled; '' or 'none' disables it.
    l0_def = train_l0.build_plan(
        train_l0.build_parser().parse_args(["--maps-dir", str(tmp_path), "--out-dir", str(tmp_path / "l0_def")])
    )
    assert l0_def["hyperparams"]["neuron_revival_every"] == 0
    assert l0_def["hyperparams"]["staged_bptt_chunks"] == "64:1.0"
    assert l0_def["staged_bptt_chunk_schedule"] == [64, 64, 64, 64, 64]

    for disable_val in ("", "none"):
        l0_off = train_l0.build_plan(
            train_l0.build_parser().parse_args(
                [
                    "--maps-dir",
                    str(tmp_path),
                    "--out-dir",
                    str(tmp_path / "l0_off"),
                    "--staged-bptt-chunks",
                    disable_val,
                ]
            )
        )
        assert l0_off["staged_bptt_chunk_schedule"] == [None, None, None, None, None]

    # L1 and L2 default to staged BPTT 32:1.0; '' or 'none' disables it.
    l1_def = train_l1.build_plan(
        train_l1.build_parser().parse_args(
            [
                "--maps-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "l1_def"),
                "--l0-checkpoint",
                str(tmp_path / "l0"),
            ]
        )
    )
    assert l1_def["hyperparams"]["staged_bptt_chunks"] == "32:1.0"
    assert l1_def["staged_bptt_chunk_schedule"] == [32, 32, 32]

    l2_def = train_l2.build_plan(
        train_l2.build_parser().parse_args(["--maps-dir", str(tmp_path), "--out-dir", str(tmp_path / "l2_def")])
    )
    assert l2_def["hyperparams"]["staged_bptt_chunks"] == "32:1.0"
    assert l2_def["staged_bptt_chunk_schedule"] == [32, 32, 32]

    # Enabled flags populate plan schedules.
    l0_on = train_l0.build_plan(
        train_l0.build_parser().parse_args(
            [
                "--maps-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "l0_on"),
                "--neuron-revival-every",
                "200",
                "--neuron-revival-threshold",
                "0.02",
                "--staged-bptt-chunks",
                "32:0.8,128:0.2",
            ]
        )
    )
    assert l0_on["hyperparams"]["neuron_revival_every"] == 200
    assert l0_on["hyperparams"]["neuron_revival_threshold"] == pytest.approx(0.02)
    assert l0_on["staged_bptt_chunk_schedule"] == [32, 32, 32, 32, 128]

    l1_on = train_l1.build_plan(
        train_l1.build_parser().parse_args(
            [
                "--maps-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "l1_on"),
                "--l0-checkpoint",
                str(tmp_path / "l0"),
                "--passes",
                "3",
                "--horizon",
                "64",
                "--neuron-revival-every",
                "150",
                "--staged-bptt-chunks",
                "32:0.6,64:0.4",
            ]
        )
    )
    assert l1_on["hyperparams"]["neuron_revival_every"] == 150
    assert l1_on["staged_bptt_chunk_schedule"] == [32, 32, 64]

    l2_on = train_l2.build_plan(
        train_l2.build_parser().parse_args(
            [
                "--maps-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "l2_on"),
                "--passes",
                "4",
                "--horizon",
                "64",
                "--neuron-revival-every",
                "100",
                "--staged-bptt-chunks",
                "16:0.75,64:0.25",
            ]
        )
    )
    assert l2_on["hyperparams"]["neuron_revival_every"] == 100
    assert l2_on["staged_bptt_chunk_schedule"] == [16, 16, 16, 64]


def test_core_train_loop_runs_live_neuron_revival_and_logs_metrics(tmp_path: Path) -> None:
    """Enabling neuron_revival_every runs cleanly inside train_level0_core and logs revival counts."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=4,
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        max_ticks=32,
        checkpoint_every=0,
        neuron_revival_every=1,
        neuron_revival_threshold=0.01,
    )
    result = train_level0_core(spec, tmp_path / "run", cfg)
    assert result.steps_completed == 2
    rows = [json.loads(line) for line in result.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    for row in rows:
        assert "revival_dormant_l1" in row
        assert "revival_revived_l1" in row
        assert row["revival_dormant_l1"] >= 0.0
        assert row["revival_revived_l1"] >= 0.0
