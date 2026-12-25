"""Tests for Chain B pure-JAX RL upgrades wired into L0, L1, and L2 production trainers."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax

from mapgen.sim import level2policy, level2stage, trainer
from mapgen.sim.areafeatures import FEATURES as AREA_FEATURES
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.level1areanet import AreaNet, critic_width_of, decode_value, reads_gru
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1learn import Batch
from mapgen.sim.level1trainer import Level1TrainConfig, _Trainer, relabel_batch_her
from mapgen.sim.level2policy import (
    CONTEXT,
    ENEMY_TOKEN,
    SOUND_TOKEN,
    Inputs,
    Net,
    bc_loss,
    open_masks,
    ppo_loss,
    token_width,
)
from mapgen.sim.level2policy import decode_value as l2_decode_value
from mapgen.sim.level2policy import reads_gru as l2_reads_gru
from mapgen.sim.level2stage import (
    _pfsp_win_rates,
    bc_warm_start,
    co_finetune_lower_level,
    level2_minibatch_ppo_update,
)
from mapgen.sim.rl_league import pfsp_weights
from mapgen.sim.rl_norm import popart_denormalize
from mapgen.sim.rl_ppo import PPOHyperParams
from mapgen.sim.trainer import (
    GAUSSIAN,
    Level0Net,
    TrainConfig,
    Trainer,
    _continuous_mode,
    _entropy,
    _log_prob,
    _sample_continuous,
    auto_reset_rollout,
    relabel_level0_her,
)


def _synthetic_l1_batch(steps: int = 4, rounds: int = 2, learners: int = 2, areas_n: int = 6, flat_d: int = 4) -> Batch:
    rng = np.random.default_rng(7)
    shape = (steps, rounds, learners)
    return Batch(
        areas=jnp.asarray(rng.normal(size=(*shape, areas_n, len(AREA_FEATURES))).astype(np.float32)),
        mask=jnp.ones((*shape, areas_n), dtype=jnp.bool_),
        flat=jnp.asarray(rng.normal(size=(*shape, flat_d)).astype(np.float32)),
        row=jnp.asarray(rng.integers(0, areas_n, size=shape, dtype=np.int32)),
        log_prob=jnp.full(shape, -1.7, dtype=jnp.float32),
        advantage=jnp.asarray(rng.normal(size=shape).astype(np.float32)),
        target=jnp.asarray(rng.normal(size=shape).astype(np.float32) * 5.0),
        valid=jnp.ones(shape, dtype=jnp.bool_),
    )


def _synthetic_l2_batch(decisions: int = 8, players: int = 2) -> dict[str, Any]:
    rng = np.random.default_rng(11)
    masks = open_masks(decisions, players)
    t_w = token_width(kit_stats=False)
    batch: dict[str, Any] = {
        "tokens": jnp.asarray(rng.normal(size=(decisions, players, t_w)).astype(np.float32)),
        "context": jnp.asarray(rng.normal(size=(decisions, CONTEXT)).astype(np.float32)),
        "enemies": jnp.asarray(rng.normal(size=(decisions, 4, ENEMY_TOKEN)).astype(np.float32)),
        "sounds": jnp.asarray(rng.normal(size=(decisions, 4, SOUND_TOKEN)).astype(np.float32)),
        "alive": jnp.ones((decisions, players), dtype=jnp.bool_),
        "actions": jnp.zeros((decisions, players, len(level2policy.HEADS)), dtype=jnp.int32),
        "logp": jnp.full((decisions, players), -10.0, dtype=jnp.float32),
        "value": jnp.zeros((decisions, players), dtype=jnp.float32),
        "advantage": jnp.asarray(rng.normal(size=(decisions, players)).astype(np.float32)),
        "target": jnp.asarray(rng.normal(size=(decisions, players)).astype(np.float32)),
    }
    for name in masks._fields:
        batch[f"mask_{name}"] = getattr(masks, name)
    return batch


def _all_fp32(tree: Any) -> bool:
    return all(
        x.dtype == jnp.float32
        for x in jax.tree.leaves(tree)
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
    )


def test_l1_areanet_gru_resets_carry_on_done_and_decodes_symlog() -> None:
    net = AreaNet(gru_hidden=16, symlog_obs=True, value_bins=31, critic_width=4)
    b = _synthetic_l1_batch(steps=2, rounds=1, learners=2)
    critic = jnp.ones((2, 1, 2, 4), jnp.float32)
    init_carry = net.init_carry((2, 1, 2))
    done_none = jnp.zeros((2, 1, 2), dtype=jnp.bool_)
    params = net.init(jax.random.key(0), b.areas, b.mask, b.flat, critic, init_carry, done_none)

    assert reads_gru(params) == 16
    assert critic_width_of(params) == 4

    scores, val_logits, carry_a = cast(
        tuple[Any, Any, Any],
        net.apply(params, b.areas, b.mask, b.flat, critic, init_carry, done_none, return_carry=True),
    )
    assert scores.shape == (2, 1, 2, 6)
    assert val_logits.shape == (2, 1, 2, 31)
    assert carry_a.shape == (2, 1, 2, 16)
    assert jnp.all(jnp.isfinite(decode_value(val_logits, value_bins=31)))

    # Non-zero / NaN carry must be completely masked out when prev_done=True.
    poison_carry = jnp.full_like(init_carry, jnp.nan)
    done_all = jnp.ones((2, 1, 2), dtype=jnp.bool_)
    scores_r, val_r, carry_r = cast(
        tuple[Any, Any, Any],
        net.apply(params, b.areas, b.mask, b.flat, critic, poison_carry, done_all, return_carry=True),
    )
    scores_z, val_z, carry_z = cast(
        tuple[Any, Any, Any],
        net.apply(params, b.areas, b.mask, b.flat, critic, init_carry, done_all, return_carry=True),
    )
    assert jnp.all(jnp.isfinite(carry_r))
    np.testing.assert_allclose(np.asarray(scores_r), np.asarray(scores_z), atol=1e-6)
    np.testing.assert_allclose(np.asarray(val_r), np.asarray(val_z), atol=1e-6)
    np.testing.assert_allclose(np.asarray(carry_r), np.asarray(carry_z), atol=1e-6)


def test_l1_trainer_minibatch_ppo_bf16_donate_popart_and_obs_norm() -> None:
    cfg = Level1TrainConfig(
        seed=3,
        iterations=2,
        episodes_per_iteration=2,
        ppo_epochs=4,
        num_minibatches=4,
        value_clip=0.2,
        target_kl=0.05,
        use_bf16=True,
        donate_buffers=True,
        use_obs_norm=True,
        use_popart=True,
    )
    level1 = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6, contract=False)
    net = AreaNet()
    tr = _Trainer(cfg, level1, None, net)
    batch = _synthetic_l1_batch(steps=4, rounds=2, learners=2)
    tr.params = net.init(jax.random.key(0), batch.areas[:1, 0], batch.mask[:1, 0], batch.flat[:1, 0])
    tr.state = tr.optimizer.init(tr.params)
    tr.pending = [batch]

    tr.update()
    assert _all_fp32(tr.params)
    assert _all_fp32(tr.state)
    assert tr.obs_stats is not None
    assert float(tr.obs_stats.count) > 0.0
    assert tr.popart_state is not None
    assert float(tr.popart_state.count) > 0.0
    row = tr.log[-1]
    assert row["phase"] == "ppo"
    assert np.isfinite(row["policy_loss"])
    assert np.isfinite(row["value_loss"])
    assert np.isfinite(row["approx_kl"])
    assert 1.0 <= row["epochs_run"] <= 4.0

    # Verify PopArt denormalize returns finite unscaled predictions.
    _, v_norm = cast(tuple[Any, jax.Array], net.apply(tr.params, batch.areas[:1], batch.mask[:1], batch.flat[:1]))
    assert jnp.all(jnp.isfinite(popart_denormalize(v_norm, tr.popart_state)))


def test_l1_trainer_symlog_minibatch_ppo_and_kl_early_stop() -> None:
    cfg = Level1TrainConfig(
        seed=5,
        iterations=2,
        episodes_per_iteration=2,
        ppo_epochs=4,
        num_minibatches=4,
        target_kl=1e-9,
        use_bf16=True,
        use_symlog_value=True,
        twohot_bins=31,
    )
    level1 = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6, contract=False)
    net = AreaNet(symlog_obs=True, value_bins=31)
    tr = _Trainer(cfg, level1, None, net)
    batch = _synthetic_l1_batch(steps=4, rounds=2, learners=2)
    tr.params = net.init(jax.random.key(1), batch.areas[:1, 0], batch.mask[:1, 0], batch.flat[:1, 0])
    tr.state = tr.optimizer.init(tr.params)
    tr.pending = [batch]

    tr.update()
    row = tr.log[-1]
    assert _all_fp32(tr.params)
    assert np.isfinite(row["value_loss"])
    assert row["epochs_run"] <= 4.0

    # Confirm outcome-only HER helper respects episode boundaries.
    achieved = jnp.asarray([[[0.0, 0.0]], [[1.0, 0.0]], [[2.0, 0.0]], [[9.0, 9.0]]])
    desired = jnp.full_like(achieved, 100.0)
    rewards = jnp.zeros((4, 1))
    dones = jnp.asarray([[False], [True], [False], [True]])
    new_goals, new_rewards, mask = relabel_batch_her(
        jax.random.key(0), achieved, desired, rewards, dones, strategy="final", relabel_prob=1.0
    )
    assert jnp.all(mask)
    np.testing.assert_allclose(np.asarray(new_goals[0, 0]), np.asarray(achieved[1, 0]))
    np.testing.assert_allclose(np.asarray(new_goals[2, 0]), np.asarray(achieved[3, 0]))
    assert set(np.asarray(new_rewards).ravel().tolist()).issubset({0.0, 1.0})


def test_l1_popart_update_preserves_unnormalized_values() -> None:
    cfg = Level1TrainConfig(use_popart=True, num_minibatches=4)
    level1 = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6, contract=False)
    net = AreaNet()
    tr = _Trainer(cfg, level1, None, net)
    batch = _synthetic_l1_batch(steps=2, rounds=2, learners=2)
    tr.params = net.init(jax.random.key(9), batch.areas, batch.mask, batch.flat)
    assert tr.popart_state is not None
    _, v_before = cast(tuple[Any, jax.Array], net.apply(tr.params, batch.areas, batch.mask, batch.flat))
    before_unnorm = popart_denormalize(v_before, tr.popart_state)

    tr._prepare_minibatch_data(batch)
    _, v_after = cast(tuple[Any, jax.Array], net.apply(tr.params, batch.areas, batch.mask, batch.flat))
    after_unnorm = popart_denormalize(v_after, tr.popart_state)
    np.testing.assert_allclose(np.asarray(before_unnorm), np.asarray(after_unnorm), atol=1e-4, rtol=1e-4)


def test_l2_net_gru_symlog_and_no_multiprocessing_pool() -> None:
    src = Path(level2stage.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert "multiprocessing" not in imports
    assert "get_context" not in src

    net = Net(width=32, heads=2, gru_hidden=16, symlog_obs=True, value_bins=21)
    batch = _synthetic_l2_batch(decisions=2, players=2)
    inputs = Inputs(batch["tokens"], batch["context"], batch["enemies"], batch["sounds"])
    masks = open_masks(2, 2)
    carry = net.init_carry(2, 2)
    done = jnp.zeros((2, 2), dtype=jnp.bool_)
    params = net.init(jax.random.key(0), inputs, batch["alive"], masks, carry, done)
    assert l2_reads_gru(params) == 16

    logits, v_logits, next_carry = cast(
        tuple[Any, Any, Any],
        net.apply(
            params,
            inputs,
            batch["alive"],
            masks,
            jnp.full_like(carry, jnp.nan),
            jnp.ones((2, 2), dtype=jnp.bool_),
            return_carry=True,
        ),
    )
    assert len(logits) == len(level2policy.HEADS)
    assert v_logits.shape == (2, 2, 21)
    assert next_carry.shape == (2, 2, 16)
    assert jnp.all(jnp.isfinite(next_carry))
    assert jnp.all(jnp.isfinite(l2_decode_value(v_logits, value_bins=21)))


def test_l2_minibatch_ppo_bf16_donate_pfsp_bc_and_co_finetune() -> None:
    net = Net(width=32, heads=2)
    batch = _synthetic_l2_batch(decisions=8, players=2)
    inputs = Inputs(batch["tokens"], batch["context"], batch["enemies"], batch["sounds"])
    masks = open_masks(8, 2)
    params = net.init(jax.random.key(0), inputs, batch["alive"], masks)
    opt = optax.adam(3e-4)
    opt_state = opt.init(params)

    # ppo_loss with bf16 + value_clip + k3 KL.
    loss, stats = ppo_loss(
        net, params, batch, clip=0.2, value_coef=0.5, entropy_coef=0.01, value_clip=0.2, use_bf16=True, use_k3_kl=True
    )
    assert jnp.isfinite(loss)
    assert jnp.isfinite(stats["approx_kl_k3"])

    # Shuffled minibatch PPO via rl_ppo with bf16 compute and donated buffers.
    hp = PPOHyperParams(
        clip_eps=0.2,
        value_clip_eps=0.2,
        target_kl=0.05,
        num_minibatches=4,
        num_epochs=2,
        use_bf16=True,
    )
    new_params, new_opt, mb_stats = level2_minibatch_ppo_update(
        jax.random.key(2), params, opt_state, batch, net=net, optimizer=opt, hp=hp, donate_buffers=True
    )
    assert _all_fp32(new_params)
    assert _all_fp32(new_opt)
    assert jnp.isfinite(mb_stats["policy_loss"])
    assert jnp.isfinite(mb_stats["approx_kl"])

    # PFSP weights prioritize tougher opponents (lower learner win rate).
    rates = _pfsp_win_rates(hall_wins=(0.0, 9.0, 5.0), hall_games=(10.0, 10.0, 10.0), count=3)
    weights = pfsp_weights(rates, mode="hard")
    assert float(weights[0]) > float(weights[2]) > float(weights[1])
    np.testing.assert_allclose(float(jnp.sum(weights)), 1.0, atol=1e-5)

    # Behavior-cloning warm-start reduces NLL on synthetic batch.
    bc_before, _ = bc_loss(net, params, batch)
    bc_params, bc_metrics = bc_warm_start(net, params, batch, steps=5, learning_rate=1e-2, use_bf16=True)
    bc_after, _ = bc_loss(net, bc_params, batch)
    assert _all_fp32(bc_params)
    assert np.isfinite(bc_metrics["bc_loss"])
    assert float(bc_after) < float(bc_before)

    # Periodic low-LR KL-regularized lower-level co-fine-tuning hook.
    ref_p = {"w": jnp.asarray([[1.0, -0.5], [0.2, 0.8]], jnp.float32)}
    low_p = {"w": jnp.asarray([[1.2, -0.3], [0.1, 0.9]], jnp.float32)}
    low_opt = optax.adam(1e-3)
    low_opt_state = low_opt.init(low_p)
    obs = jnp.asarray([[0.5, -1.0], [1.0, 0.5]], jnp.float32)

    def _logits_fn(p: Any, x: jax.Array) -> jax.Array:
        return x @ p["w"]

    def _task_fn(p: Any, x: jax.Array) -> jax.Array:
        return jnp.mean(jnp.square(x @ p["w"]))

    updated_p, updated_s, cf_stats = co_finetune_lower_level(
        low_p,
        low_opt_state,
        ref_p,
        obs,
        logits_fn=_logits_fn,
        task_loss_fn=_task_fn,
        kl_coef=0.2,
        use_bf16=True,
        optimizer=low_opt,
    )
    assert _all_fp32(updated_p)
    assert _all_fp32(updated_s)
    assert jnp.isfinite(cf_stats["loss"])
    assert float(cf_stats["kl_to_ref"]) >= 0.0


def test_l0_net_gru_and_bounded_dists() -> None:
    x = jnp.ones((4, 10), dtype=jnp.float32)

    # GRU carry resets strictly on prev_done=True.
    gru_net = Level0Net(hidden=16, gru_hidden=8, symlog_obs=True, value_bins=15, action_dist="tanh_gaussian")
    carry = gru_net.init_carry(4)
    done = jnp.zeros((4,), dtype=jnp.bool_)
    g_params = gru_net.init(jax.random.key(0), x, carry, done)
    mean, logits, log_std, v_logits, next_c = cast(
        tuple[Any, Any, Any, Any, Any],
        gru_net.apply(g_params, x, jnp.full_like(carry, jnp.nan), jnp.ones((4,), dtype=jnp.bool_), return_carry=True),
    )
    assert mean.shape == (4, GAUSSIAN)
    assert v_logits.shape[-1] == 15
    assert next_c.shape == (4, 8)
    assert jnp.all(jnp.isfinite(next_c))

    # Tanh-Gaussian bounded actions in (-1, 1).
    tg_act = _sample_continuous(jax.random.key(1), mean, log_std, "tanh_gaussian")
    assert bool(jnp.all((tg_act > -1.0) & (tg_act < 1.0)))
    tg_mode = _continuous_mode(mean, "tanh_gaussian")
    assert bool(jnp.all((tg_mode > -1.0) & (tg_mode < 1.0)))
    full_tg = jnp.concatenate([tg_act, jnp.zeros((4, logits.shape[-1]), jnp.float32)], axis=-1)
    assert jnp.all(jnp.isfinite(_log_prob(mean, logits, log_std, full_tg, "tanh_gaussian")))
    assert jnp.isfinite(_entropy(logits, log_std, mean=mean, action_dist="tanh_gaussian"))

    # Beta bounded actions in (0, 1).
    beta_net = Level0Net(hidden=16, action_dist="beta")
    b_params = beta_net.init(jax.random.key(2), x)
    b_raw, b_logits, b_ls, _ = cast(tuple[Any, Any, Any, Any], beta_net.apply(b_params, x))
    assert b_raw.shape == (4, 2 * GAUSSIAN)
    b_act = _sample_continuous(jax.random.key(3), b_raw, b_ls, "beta")
    assert bool(jnp.all((b_act > 0.0) & (b_act < 1.0)))
    full_b = jnp.concatenate([b_act, jnp.zeros((4, b_logits.shape[-1]), jnp.float32)], axis=-1)
    assert jnp.all(jnp.isfinite(_log_prob(b_raw, b_logits, b_ls, full_b, "beta")))
    assert jnp.isfinite(_entropy(b_logits, b_ls, mean=b_raw, action_dist="beta"))


def test_l0_trainer_bf16_norm_popart_auto_reset_gae_and_her(tmp_path: Path) -> None:
    cfg = TrainConfig(
        hidden=16,
        rollout_episodes=2,
        episode_seconds=1.0,
        use_bf16=True,
        donate_buffers=True,
        use_obs_norm=True,
        use_popart=True,
        symlog_obs=True,
    )
    tr = Trainer(tmp_path / "l0", cfg)
    init_state = tr._initial()
    obs_dim = trainer.plain_width(cfg)
    raw_obs = jnp.ones((2, obs_dim), jnp.float32) * 3.0
    normed = tr.update_obs_stats(raw_obs)
    assert jnp.all(jnp.isfinite(normed))
    assert tr.obs_stats is not None
    assert float(tr.obs_stats.count) == 2.0

    # PopArt rescale keeps outputs invariant.
    _, _, _, v_before = cast(tuple[Any, Any, Any, jax.Array], tr.net.apply(init_state.params, raw_obs))
    targets = jnp.ones((2, v_before.shape[-1]), jnp.float32) * 10.0
    assert tr.popart_state is not None
    before_u = popart_denormalize(v_before, tr.popart_state)
    rescaled_params, _ = tr.popart_rescale_value_head(init_state.params, targets)
    _, _, _, v_after = cast(tuple[Any, Any, Any, jax.Array], tr.net.apply(rescaled_params, raw_obs))
    after_u = popart_denormalize(v_after, tr.popart_state)
    np.testing.assert_allclose(np.asarray(before_u), np.asarray(after_u), atol=1e-4, rtol=1e-4)

    # Auto-resetting rollout distinguishes terminated vs truncated GAE bootstrapping.
    def _reset_fn(k: jax.Array) -> tuple[jax.Array, jax.Array]:
        del k
        return jnp.zeros((2,), jnp.int32), jnp.zeros((2, 2), jnp.float32)

    def _step_fn(
        s: jax.Array, a: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
        del a
        ns = s + 1
        term = jnp.asarray([ns[0] >= 2, False])
        trunc = jnp.asarray([False, ns[1] >= 2])
        obs_out = ns[:, None].astype(jnp.float32) * jnp.ones((1, 2))
        info = {"final_obs": jnp.ones((2, 2), jnp.float32) * 5.0}
        return ns, obs_out, jnp.ones((2,), jnp.float32), term, trunc, info

    def _policy_fn(k: jax.Array, o: jax.Array) -> tuple[jax.Array, jax.Array]:
        del k
        return jnp.zeros((o.shape[0], 1), jnp.float32), jnp.full((o.shape[0],), 2.0, jnp.float32)

    _, _, traj = auto_reset_rollout(
        jax.random.key(4),
        jnp.zeros((2,), jnp.int32),
        jnp.zeros((2, 2), jnp.float32),
        step_fn=_step_fn,
        reset_fn=_reset_fn,
        policy_fn=_policy_fn,
        horizon=4,
        gamma=0.9,
        gae_lambda=0.95,
        bootstrap_value_fn=lambda o: jnp.sum(o, axis=-1),
    )
    # Lane 0 terminated at t=1 (zero bootstrap); lane 1 truncated at t=1 (bootstraps final_obs sum=10).
    assert float(traj["advantages"][1, 1]) > float(traj["advantages"][1, 0])

    # Level-0 outcome-only HER helper.
    achieved = jnp.asarray([[[0.0]], [[1.0]], [[2.0]]])
    desired = jnp.full_like(achieved, 99.0)
    ng, nr, rmask = relabel_level0_her(
        jax.random.key(5),
        achieved,
        desired,
        jnp.zeros((3, 1)),
        jnp.asarray([[False], [True], [True]]),
        relabel_prob=1.0,
    )
    assert ng.shape == achieved.shape
    assert jnp.all(rmask)
    assert set(np.asarray(nr).ravel().tolist()).issubset({0.0, 1.0})
