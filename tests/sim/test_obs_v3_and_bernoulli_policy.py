"""Tests for obs_v3 compact L0 layout and Policy v2 hybrid Tanh-Gaussian + Bernoulli action heads."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    FLAT_BINARY_ACTION_INDICES,
    FLAT_CATEGORICAL_ACTION_SLICES,
    FLAT_FIRE_IDX,
    FLAT_SIDERAIL_IDX,
    PICKUP_ACTION_DIM,
    decode_flat_action,
    decode_per_agent_flat_actions,
    flat_binary_action_indices,
)
from mapgen.sim.core.ballistics import BallisticsTables, LauncherTables
from mapgen.sim.core.checkpoint import (
    META_NAME,
    POLICY_VERSION,
    load_core_checkpoint,
    load_core_policy,
    save_core_checkpoint,
)
from mapgen.sim.core.exams_eval import _eval_policy_step, _extract_policy_meta, evaluate_policy_on_map
from mapgen.sim.core.exams_l0 import evaluate_l0_combat_on_map
from mapgen.sim.core.exams_metrics import CoreExamConfig
from mapgen.sim.core.explosives import ORD_ROCKET
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    eval_frozen_policy_single,
    make_level1_hierarchical_env,
    make_level2_commander_env_from_map_spec,
)
from mapgen.sim.core.hierarchy_frozen import _align_lower_obs
from mapgen.sim.core.state import BucketCaps, init_gear_state
from mapgen.sim.core.step import (
    BASE_OBS_DIM,
    COOKING_OBS_DIM,
    ENEMY_COUNT_TANH_SCALE,
    ENEMY_LIGHT_SPOT_DIM,
    ENEMY_SET_DIM,
    ENEMY_SET_K,
    ENEMY_SLOT_DIM,
    ENEMY_WEAPON_RANGE_SCALE,
    HEARING_OBS_DIM,
    L1_C4_ACTIVE_OBS_DIM,
    LEGACY_OBS_LAYOUT_VERSION,
    LEGACY_V6_OBS_LAYOUT_VERSION,
    LEGACY_V7_ENEMY_OBS_DIM,
    LEGACY_V7_OBS_LAYOUT_VERSION,
    MACRO_OBS_DIM,
    OBJECTIVE_OBS_DIM,
    OBS_LAYOUT_VERSION,
    OBS_VIS_ENEMIES_COUNT_IDX,
    ORDNANCE_STOCK_OBS_DIM,
    WEAPON_OBS_DIM,
    build_obs,
    enemy_launcher_props_for_tables,
    enemy_set_obs_start,
    enemy_weapon_props_for_tables,
    l0_obs_dim,
    obs_dim,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
    train_level1_core,
    train_level2_core,
)
from mapgen.sim.core.train_runner_pfsp import _eval_pfsp_opponent_actions
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_dist import (
    bernoulli_entropy,
    bernoulli_log_prob,
    bernoulli_mode,
    bernoulli_sample,
    categorical_entropy,
    categorical_log_prob,
    hybrid_bernoulli_entropy_from_raw,
    hybrid_bernoulli_log_prob,
    hybrid_bernoulli_mode,
    hybrid_bernoulli_sample_with_raw,
    tanh_gaussian_entropy_from_raw,
    tanh_gaussian_log_prob,
    tanh_gaussian_mode,
)
from mapgen.sim.rl_norm import init_running_stats, update_running_stats
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, TrainerConfig, encode_enemy_set, init_train_state


def test_obs_v3_dimensions_and_binary_action_indices() -> None:
    """Verify obs_v8 layout constants and flat binary trigger index mapping."""
    assert OBS_LAYOUT_VERSION == 8
    assert POLICY_VERSION == 2
    assert BASE_OBS_DIM == 37
    assert ENEMY_LIGHT_SPOT_DIM == 10
    assert COOKING_OBS_DIM == 2
    assert L1_C4_ACTIVE_OBS_DIM == 1
    assert MACRO_OBS_DIM == 10
    assert FLAT_BINARY_ACTION_INDICES == (8, 9, 10, 11, 12, 13, 14, 15, 20)
    assert FLAT_CATEGORICAL_ACTION_SLICES == ((4, 7), (16, 20))
    assert flat_binary_action_indices(FLAT_ACTION_DIM) == FLAT_BINARY_ACTION_INDICES
    assert flat_binary_action_indices(PICKUP_ACTION_DIM) == (*FLAT_BINARY_ACTION_INDICES, FLAT_ACTION_DIM)

    caps = BucketCaps(rays=32)
    assert l0_obs_dim(caps) == 301
    assert obs_dim(caps) == 319
    assert obs_dim(caps) - l0_obs_dim(caps) == ORDNANCE_STOCK_OBS_DIM + L1_C4_ACTIVE_OBS_DIM + MACRO_OBS_DIM


def test_magazine_empty_and_reserved_enemy_light_spot_channels() -> None:
    """obs_v3 exposes crisp magazine_empty (clip <= 0) at idx 19 and 10 zero-reserved enemy_light_spot floats."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    state, _ = sim_reset(jax.random.PRNGKey(60), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    weapon = state.agents.weapon._replace(
        ammo_in_clip=jnp.asarray([[0, 5, 0, 30]], dtype=jnp.int16),
    )
    obs = build_obs(
        state._replace(agents=state.agents._replace(weapon=weapon)),
        spec.config,
        max_ticks=100,
        tables=spec.tables,
    )
    # Channel 19 is magazine_empty (1.0 when clip <= 0, 0.0 when clip > 0).
    np.testing.assert_allclose(np.asarray(obs[0, :, 19]), [1.0, 0.0, 1.0, 0.0], atol=1e-6)
    # 10 zero-reserved enemy_light_spot channels precede the trailing cooking block in L0 obs.
    l0_end = l0_obs_dim(spec.config.caps)
    spots_end = l0_end - COOKING_OBS_DIM
    spots = np.asarray(obs[0, :, spots_end - ENEMY_LIGHT_SPOT_DIM : spots_end])
    assert spots.shape == (4, ENEMY_LIGHT_SPOT_DIM)
    assert np.all(spots == 0.0)


def test_siderail_obs_and_shared_toggle_drives_light_or_laser() -> None:
    """Single siderail_on binary channel drives light_on (if has_light) or laser_on (if has_laser)."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    state, _ = sim_reset(jax.random.PRNGKey(50), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    # Agent 0 has flashlight only; agent 1 has laser only; agent 2 has neither.
    gear = init_gear_state(
        1,
        spec.config.caps,
        has_light=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        has_laser=jnp.asarray([[False, True, False, False]], dtype=jnp.bool_),
    )
    s0 = state._replace(gear=gear)
    # Toggle siderail ON for all agents via act[FLAT_SIDERAIL_IDX] = 1.0.
    act_on = (
        jnp.zeros((1, spec.config.caps.agents, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, :, FLAT_SIDERAIL_IDX].set(1.0)
    )
    s1, out1 = sim_step(jax.random.PRNGKey(51), s0, decode_per_agent_flat_actions(act_on), spec.tables, spec.config)
    assert s1.gear is not None
    assert bool(s1.gear.light_on[0, 0])
    assert not bool(s1.gear.laser_on[0, 0])
    assert not bool(s1.gear.light_on[0, 1])
    assert bool(s1.gear.laser_on[0, 1])
    assert not bool(s1.gear.light_on[0, 2])
    assert not bool(s1.gear.laser_on[0, 2])

    obs1 = build_obs(s1, spec.config, max_ticks=100, tables=spec.tables)
    # Channels 28=has_light, 29=has_laser, 30=siderail_on.
    np.testing.assert_allclose(np.asarray(obs1[0, 0, 28:31]), [1.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(obs1[0, 1, 28:31]), [0.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(obs1[0, 2, 28:31]), [0.0, 0.0, 0.0], atol=1e-6)

    # Toggle siderail OFF via act[15] = 0.0.
    act_off = jnp.zeros((1, spec.config.caps.agents, FLAT_ACTION_DIM), dtype=jnp.float32)
    s2, _ = sim_step(jax.random.PRNGKey(52), s1, decode_per_agent_flat_actions(act_off), spec.tables, spec.config)
    assert s2.gear is not None
    assert not bool(s2.gear.light_on[0, 0])
    assert not bool(s2.gear.laser_on[0, 1])
    obs2 = build_obs(s2, spec.config, max_ticks=100, tables=spec.tables)
    np.testing.assert_allclose(np.asarray(obs2[0, 0, 28:31]), [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(obs2[0, 1, 28:31]), [0.0, 1.0, 0.0], atol=1e-6)
    assert out1.obs.shape[-1] == obs_dim(spec.config.caps)


def test_bernoulli_primitives_exact_log_prob_entropy_and_gradients() -> None:
    """Bernoulli log_prob, entropy, mode, and gradients match exact formulas without NaN at extreme logits."""
    logits = jnp.asarray([[-100.0, -2.0, 0.0, 2.0, 100.0]], dtype=jnp.float32)
    sample, lp_sample = bernoulli_sample(jax.random.PRNGKey(0), logits)
    assert set(np.asarray(sample).reshape(-1).tolist()).issubset({0.0, 1.0})
    np.testing.assert_allclose(np.asarray(lp_sample), np.asarray(bernoulli_log_prob(logits, sample)), atol=1e-6)

    # Mode is strictly (logit > 0) in {0.0, 1.0}.
    mode = bernoulli_mode(logits)
    np.testing.assert_array_equal(np.asarray(mode), np.asarray([[0.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float32))

    # Exact closed-form entropy: H(0) = ln(2), H(+-100) = 0, finite gradients everywhere.
    ent_zero = float(bernoulli_entropy(jnp.zeros((1, 1), dtype=jnp.float32))[0])
    np.testing.assert_allclose(ent_zero, math.log(2.0), atol=1e-6)
    ent_extreme = float(bernoulli_entropy(jnp.asarray([[100.0, -100.0]], dtype=jnp.float32))[0])
    assert np.isfinite(ent_extreme)
    assert ent_extreme < 1e-6

    # Gradients w.r.t. logits are exact: d/dz log p(a|z) = a - sigmoid(z).
    test_logits = jnp.asarray([-3.0, -0.5, 0.0, 0.7, 4.0], dtype=jnp.float32)
    test_action = jnp.asarray([0.0, 1.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
    grad_lp = jax.grad(lambda z: bernoulli_log_prob(z, test_action))(test_logits)
    expected_grad_lp = test_action - jax.nn.sigmoid(test_logits)
    np.testing.assert_allclose(np.asarray(grad_lp), np.asarray(expected_grad_lp), atol=1e-6)

    # Entropy gradient: d/dz H(z) = -z * p * (1 - p).
    grad_ent = jax.grad(bernoulli_entropy)(test_logits)
    p = jax.nn.sigmoid(test_logits)
    expected_grad_ent = -test_logits * p * (1.0 - p)
    np.testing.assert_allclose(np.asarray(grad_ent), np.asarray(expected_grad_ent), atol=1e-6)

    # Extreme logits produce finite gradients (zero NaN).
    extreme_grad_lp = jax.grad(lambda z: bernoulli_log_prob(z, jnp.asarray([1.0, 0.0])))(
        jnp.asarray([100.0, -100.0], dtype=jnp.float32)
    )
    extreme_grad_ent = jax.grad(bernoulli_entropy)(jnp.asarray([100.0, -100.0], dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(extreme_grad_lp)))
    assert np.all(np.isfinite(np.asarray(extreme_grad_ent)))


def test_hybrid_bernoulli_sampling_exact_log_prob_entropy_and_decode_parity() -> None:
    """Hybrid sampling produces exact {0,1} binary triggers, exact log_prob/entropy sum, and valid SimAction."""
    bin_idx = FLAT_BINARY_ACTION_INDICES
    cat_set = {i for s, e in FLAT_CATEGORICAL_ACTION_SLICES for i in range(s, e)}
    cont_idx = tuple(i for i in range(FLAT_ACTION_DIM) if i not in set(bin_idx) and i not in cat_set)
    assert (len(cont_idx), len(bin_idx)) == (5, 9)

    pi_raw = jax.random.normal(jax.random.PRNGKey(1), (8, FLAT_ACTION_DIM), dtype=jnp.float32)
    cont_log_std = jnp.linspace(-1.0, 0.2, len(cont_idx), dtype=jnp.float32)

    act, raw_u, lp_sample = hybrid_bernoulli_sample_with_raw(
        jax.random.PRNGKey(2),
        pi_raw,
        cont_log_std,
        bin_idx,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        log_std_min=-5.0,
        log_std_max=0.5,
    )
    assert act.shape == (8, FLAT_ACTION_DIM)
    # Binary channels are strictly in {0.0, 1.0}; continuous channels strictly in (-1.0, 1.0).
    bin_vals = np.asarray(act[:, list(bin_idx)])
    assert set(bin_vals.reshape(-1).tolist()).issubset({0.0, 1.0})
    cont_vals = np.asarray(act[:, list(cont_idx)])
    assert np.all(cont_vals > -1.0)
    assert np.all(cont_vals < 1.0)

    # Exact log_prob equals sum(TanhGaussian(cont)) + sum(Bernoulli(bin)) + sum(Categorical(cat)).
    lp_eval = hybrid_bernoulli_log_prob(
        pi_raw,
        cont_log_std,
        act,
        bin_idx,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        raw_action=raw_u,
        log_std_min=-5.0,
        log_std_max=0.5,
    )
    cont_ls_bc = jnp.broadcast_to(cont_log_std[None, :], (8, len(cont_idx)))
    ref_lp = tanh_gaussian_log_prob(
        pi_raw[:, list(cont_idx)],
        cont_ls_bc,
        act[:, list(cont_idx)],
        raw_action=raw_u[:, list(cont_idx)],
        log_std_min=-5.0,
        log_std_max=0.5,
    ) + bernoulli_log_prob(pi_raw[:, list(bin_idx)], act[:, list(bin_idx)])
    for cat_s, cat_e in FLAT_CATEGORICAL_ACTION_SLICES:
        ref_lp = ref_lp + categorical_log_prob(pi_raw[:, cat_s:cat_e], act[:, cat_s:cat_e])
    np.testing.assert_allclose(np.asarray(lp_sample), np.asarray(lp_eval), atol=1e-5)
    np.testing.assert_allclose(np.asarray(lp_eval), np.asarray(ref_lp), atol=1e-5)

    # Exact entropy equals sum(TanhGaussian(cont)) + sum(Bernoulli(bin)).
    ent_eval = hybrid_bernoulli_entropy_from_raw(
        pi_raw,
        cont_log_std,
        act,
        bin_idx,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        raw_action=raw_u,
        log_std_min=-5.0,
        log_std_max=0.5,
    )
    ref_ent = (
        tanh_gaussian_entropy_from_raw(
            pi_raw[:, list(cont_idx)],
            cont_ls_bc,
            act[:, list(cont_idx)],
            raw_action=raw_u[:, list(cont_idx)],
            log_std_min=-5.0,
            log_std_max=0.5,
        )
        + bernoulli_entropy(pi_raw[:, list(bin_idx)])
        + sum(categorical_entropy(pi_raw[:, s:e]) for s, e in FLAT_CATEGORICAL_ACTION_SLICES)
    )
    np.testing.assert_allclose(np.asarray(ent_eval), np.asarray(ref_ent), atol=1e-5)

    # Deterministic mode maps continuous -> tanh(mean), binary -> {0.0, 1.0}, and categorical -> one_hot(argmax).
    det = hybrid_bernoulli_mode(pi_raw, bin_idx, categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES)
    np.testing.assert_allclose(
        np.asarray(det[:, list(cont_idx)]),
        np.asarray(tanh_gaussian_mode(pi_raw[:, list(cont_idx)])),
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        np.asarray(det[:, list(bin_idx)]),
        np.asarray((pi_raw[:, list(bin_idx)] > 0.0).astype(jnp.float32)),
    )

    # Every binary channel == 1.0 activates its SimAction flag (including >0.5 throw_frag and detonate_c4).
    all_on = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, list(bin_idx)].set(1.0)
    all_off = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
    sim_on = decode_flat_action(all_on, 1, 2, controlled_agent=0)
    sim_off = decode_flat_action(all_off, 1, 2, controlled_agent=0)
    assert bool(sim_on.move.want_sprint[0, 0])
    assert not bool(sim_off.move.want_sprint[0, 0])
    assert bool(sim_on.move.want_jump[0, 0])
    assert not bool(sim_off.move.want_jump[0, 0])
    assert bool(sim_on.move.want_slide[0, 0])
    assert not bool(sim_off.move.want_slide[0, 0])
    assert bool(sim_on.combat.fire[0, 0])
    assert not bool(sim_off.combat.fire[0, 0])
    assert bool(sim_on.combat.reload[0, 0])
    assert not bool(sim_off.combat.reload[0, 0])
    assert bool(sim_on.combat.sights_up[0, 0])
    assert not bool(sim_off.combat.sights_up[0, 0])
    assert int(sim_on.ordnance.throw_kind[0, 0]) > 0
    assert int(sim_off.ordnance.throw_kind[0, 0]) == 0
    assert sim_on.ordnance.throw_underhand is not None
    assert sim_off.ordnance.throw_underhand is not None
    assert (bool(sim_on.ordnance.throw_underhand[0, 0]), bool(sim_off.ordnance.throw_underhand[0, 0])) == (True, False)
    assert sim_on.gear_toggles is not None
    assert sim_off.gear_toggles is not None
    assert (bool(sim_on.gear_toggles[0, 0, 0]), bool(sim_off.gear_toggles[0, 0, 0])) == (True, False)


def test_hybrid_policy_params_log_std_shape_and_inference_parity(tmp_path: Path) -> None:
    """pi_log_std stores only continuous channels and deterministic inference matches across all paths."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    res = train_level0_core(
        spec,
        tmp_path / "l0_hybrid",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            checkpoint_every=1,
            seed=7,
        ),
    )
    assert res.checkpoint_path is not None
    pol = load_core_policy(res.checkpoint_path)
    meta = pol.meta

    assert meta["policy_version"] == POLICY_VERSION
    assert meta["obs_dim"] == l0_obs_dim(spec.config.caps)
    assert meta["action_dim"] == FLAT_ACTION_DIM
    assert meta["extra_meta"]["action_dist"] == "hybrid_bernoulli"
    assert meta["extra_meta"]["binary_action_indices"] == list(FLAT_BINARY_ACTION_INDICES)
    # pi_log_std has ONLY the 7 continuous channels (excluding binary + 9-way categorical heads).
    assert pol.params.pi_log_std is not None
    cat_count = sum(e - s for s, e in FLAT_CATEGORICAL_ACTION_SLICES)
    assert pol.params.pi_log_std.shape == (FLAT_ACTION_DIM - len(FLAT_BINARY_ACTION_INDICES) - cat_count,)

    # Deterministic inference matches bit-for-bit across checkpoint, hierarchy_frozen, exams_eval, and PFSP.
    obs_l0 = jax.random.normal(jax.random.PRNGKey(21), (3, l0_obs_dim(spec.config.caps)), dtype=jnp.float32)
    hidden = jnp.zeros((3, 16), dtype=jnp.float32)
    done = jnp.zeros((3,), dtype=jnp.bool_)

    act_ckpt, h_ckpt, pi_raw = pol.act_fn(obs_l0, hidden, prev_done=done, deterministic=True)
    act_hier, h_hier = eval_frozen_policy_single(pol, obs_l0, hidden, done)
    p_meta = _extract_policy_meta(pol)
    act_exam, h_exam = _eval_policy_step(
        pol.params, pol.obs_norm, obs_l0, hidden, done_b=done, p_meta=p_meta, deterministic=True
    )

    np.testing.assert_allclose(np.asarray(act_ckpt), np.asarray(act_hier), atol=1e-6)
    np.testing.assert_allclose(np.asarray(act_ckpt), np.asarray(act_exam), atol=1e-6)
    np.testing.assert_allclose(np.asarray(h_ckpt), np.asarray(h_hier), atol=1e-6)
    np.testing.assert_allclose(np.asarray(h_ckpt), np.asarray(h_exam), atol=1e-6)

    # PFSP opponent evaluation also matches.
    num_rays = int(spec.config.caps.rays)
    rl_cfg = CoreTrainConfig(hidden_dim=16, num_rays=num_rays).to_rl_trainer_config(
        level="level0", action_dim=FLAT_ACTION_DIM, obs_width=l0_obs_dim(spec.config.caps), num_rays=num_rays
    )
    env_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(l0_obs_dim(spec.config.caps),), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=3,
        num_agents=1,
        max_episode_steps=4,
    )
    model = RecurrentActorCritic.from_spec(env_spec, rl_cfg)
    act_pfsp, _ = _eval_pfsp_opponent_actions(model, pol.params, pol.obs_norm, hidden[:, None, :], obs_l0[:, None, :])
    np.testing.assert_allclose(np.asarray(act_pfsp[:, 0, :]), np.asarray(act_ckpt), atol=1e-6)

    # Stochastic sampling via act_fn(deterministic=False) emits exact {0.0, 1.0} on binary channels.
    act_samp, _, _ = pol.act_fn(obs_l0, hidden, prev_done=done, deterministic=False, key=jax.random.PRNGKey(99))
    assert set(np.asarray(act_samp[:, list(FLAT_BINARY_ACTION_INDICES)]).reshape(-1).tolist()).issubset({0.0, 1.0})
    assert pi_raw.shape == (3, FLAT_ACTION_DIM)


def test_checkpoint_fail_fast_on_old_policy_version_and_log_std_mismatch(tmp_path: Path) -> None:
    """Old checkpoints without policy_version=2 or with mismatched pi_log_std shape fail fast."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    res = train_level0_core(
        spec,
        tmp_path / "l0_v2",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=4,
            hidden_dim=8,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            checkpoint_every=1,
        ),
    )
    assert res.checkpoint_path is not None
    meta_path = res.checkpoint_path / META_NAME
    orig_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Missing policy_version (simulating pre-cutover obs_v2 checkpoint) fails fast.
    no_pv = {k: v for k, v in orig_meta.items() if k != "policy_version"}
    meta_path.write_text(json.dumps(no_pv), encoding="utf-8")
    with pytest.raises(ValueError, match="policy_version"):
        load_core_policy(res.checkpoint_path)

    # Old policy_version=1 fails fast.
    old_pv = {**orig_meta, "policy_version": 1}
    meta_path.write_text(json.dumps(old_pv), encoding="utf-8")
    with pytest.raises(ValueError, match="policy_version"):
        load_core_policy(res.checkpoint_path)

    # Mismatched action_dist vs pi_log_std shape (claiming tanh_gaussian with 7-dim pi_log_std) fails fast.
    bad_dist = {
        **orig_meta,
        "extra_meta": {**orig_meta["extra_meta"], "action_dist": "tanh_gaussian"},
    }
    meta_path.write_text(json.dumps(bad_dist), encoding="utf-8")
    with pytest.raises(ValueError, match="pi_log_std"):
        load_core_policy(res.checkpoint_path)

    # Restore valid meta and verify resume mismatch against tanh_gaussian template fails fast.
    meta_path.write_text(json.dumps(orig_meta), encoding="utf-8")
    l0_w = l0_obs_dim(spec.config.caps)
    env = EnvSpec(
        obs_spec=ArraySpec(shape=(l0_w,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=2,
        num_agents=1,
        max_episode_steps=4,
    )

    def _reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
        del key, params
        return jnp.zeros((2,), dtype=jnp.float32), jnp.zeros((2, l0_w), dtype=jnp.float32)

    tg_template = init_train_state(
        jax.random.PRNGKey(5), env, _reset, None, TrainerConfig(hidden_dim=8, action_dist="tanh_gaussian")
    )
    with pytest.raises(ValueError, match="pi_log_std"):
        load_core_checkpoint(res.checkpoint_path, tg_template)


def test_exam_sampled_vs_deterministic_binary_rate_visibility(tmp_path: Path) -> None:
    """CoreExamConfig(deterministic=False) exposes sampled binary trigger rates vs deterministic logit > 0."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    l0_w = l0_obs_dim(spec.config.caps)
    env = EnvSpec(
        obs_spec=ArraySpec(shape=(l0_w,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=1,
        num_agents=1,
        max_episode_steps=4,
    )

    def _reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
        del key, params
        return jnp.zeros((1,), dtype=jnp.float32), jnp.zeros((1, l0_w), dtype=jnp.float32)

    rl_cfg = TrainerConfig(
        hidden_dim=8,
        action_dist="hybrid_bernoulli",
        binary_action_indices=FLAT_BINARY_ACTION_INDICES,
    )
    state = init_train_state(jax.random.PRNGKey(33), env, _reset, None, rl_cfg)
    # Zero pi_w and set fire logit bias to -1.1 (p ~ 0.25): deterministic=0%, sampled ~25%.
    pi_b = jnp.full((FLAT_ACTION_DIM,), -4.0, dtype=jnp.float32).at[FLAT_FIRE_IDX].set(-1.1)
    state = state._replace(params=state.params._replace(pi_w=jnp.zeros_like(state.params.pi_w), pi_b=pi_b))
    ckpt_dir = tmp_path / "fire_25pct"
    save_core_checkpoint(
        ckpt_dir,
        state,
        level="level0",
        obs_dim=l0_w,
        action_dim=FLAT_ACTION_DIM,
        config=CoreTrainConfig(num_rays=8, hidden_dim=8, action_dist="hybrid_bernoulli"),
        step=1,
        prng_key=jax.random.PRNGKey(34),
        extra_meta={
            "obs_layout_version": OBS_LAYOUT_VERSION,
            "action_dist": "hybrid_bernoulli",
            "binary_action_indices": list(FLAT_BINARY_ACTION_INDICES),
        },
    )
    pol = load_core_policy(ckpt_dir)

    det_metrics = evaluate_policy_on_map(
        spec, pol, cfg=CoreExamConfig(episodes_per_map=4, max_ticks=30, seed=1, deterministic=True)
    )
    samp_metrics = evaluate_policy_on_map(
        spec, pol, cfg=CoreExamConfig(episodes_per_map=4, max_ticks=30, seed=1, deterministic=False)
    )
    assert det_metrics.fire_order_frac == 0.0
    assert 0.05 < samp_metrics.fire_order_frac < 0.6

    l0_det_metrics = evaluate_l0_combat_on_map(
        spec, pol, cfg=CoreExamConfig(episodes_per_map=4, max_ticks=30, seed=1, deterministic=True), max_ticks=30
    )
    l0_samp_metrics = evaluate_l0_combat_on_map(
        spec, pol, cfg=CoreExamConfig(episodes_per_map=4, max_ticks=30, seed=1, deterministic=False), max_ticks=30
    )
    assert l0_det_metrics.fire_order_frac == 0.0
    assert 0.05 < l0_samp_metrics.fire_order_frac < 0.6


def test_l0_l1_l2_smoke_pipeline_obs_v3_hybrid_bernoulli(tmp_path: Path) -> None:
    """End-to-end L0 -> L1 -> L2 training and hierarchical rollout smoke test with obs_v3 + hybrid_bernoulli."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)

    l0_res = train_level0_core(
        spec,
        tmp_path / "l0",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            include_l1_directive=True,
            checkpoint_every=1,
            seed=101,
        ),
    )
    assert l0_res.checkpoint_path is not None

    l1_res = train_level1_core(
        spec,
        tmp_path / "l1",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=True,
            checkpoint_every=1,
            seed=102,
        ),
    )
    assert l1_res.checkpoint_path is not None

    l2_res = train_level2_core(
        spec,
        tmp_path / "l2",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l1_res.checkpoint_path,
            l0_checkpoint=l0_res.checkpoint_path,
            checkpoint_every=1,
            seed=103,
        ),
    )
    assert l2_res.checkpoint_path is not None

    l0_pol = load_core_policy(l0_res.checkpoint_path)
    l1_pol = load_core_policy(l1_res.checkpoint_path)
    l2_pol = load_core_policy(l2_res.checkpoint_path)
    assert l0_pol.meta["extra_meta"]["action_dist"] == "hybrid_bernoulli"
    assert l1_pol.meta["extra_meta"]["action_dist"] == "hybrid_bernoulli"
    assert l2_pol.meta["extra_meta"]["action_dist"] == "tanh_gaussian"

    # Verify hierarchical L1->L0 and L2->L1->L0 envs step cleanly.
    _, h1_reset, h1_step = make_level1_hierarchical_env(
        spec.tables, spec.config, lower_policy=l0_pol, decision_stride=2, batch_size=2, rules=spec.rules, max_ticks=12
    )
    s1, o1 = h1_reset(jax.random.PRNGKey(201), spec.tables)
    assert o1.shape == (2, obs_dim(spec.config.caps))
    _, out1 = h1_step(jax.random.PRNGKey(202), s1, jnp.zeros((2, L1_ACTION_DIM), dtype=jnp.float32), spec.tables)
    assert np.all(np.isfinite(np.asarray(out1.obs)))

    cmd_spec, h2_reset, h2_step = make_level2_commander_env_from_map_spec(
        spec, lower_policy=l1_pol, l0_policy=l0_pol, decision_stride=2, batch_size=2, max_ticks=12
    )
    s2, o2 = h2_reset(jax.random.PRNGKey(203), spec.tables)
    assert o2.shape == (2, cmd_spec.obs_spec.shape[0])
    _, out2 = h2_step(
        jax.random.PRNGKey(204),
        s2,
        jnp.zeros((2, cmd_spec.action_spec.shape[0]), dtype=jnp.float32),
        spec.tables,
    )
    assert np.all(np.isfinite(np.asarray(out2.obs)))


def test_enemy_set_attention_permutation_invariance_and_arbitrary_k(tmp_path: Path) -> None:
    """2-head cross-attention over enemy slots is permutation-invariant (even with ObsNorm) and works for any K."""
    rays = 8
    caps = BucketCaps(agents=8, rays=rays)
    width = l0_obs_dim(caps)
    e_start = enemy_set_obs_start(rays)
    e_end = e_start + ENEMY_SET_DIM
    env_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(width,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=2,
        num_agents=1,
        max_episode_steps=4,
    )
    rl_cfg = TrainerConfig(
        hidden_dim=16,
        action_dist="hybrid_bernoulli",
        binary_action_indices=FLAT_BINARY_ACTION_INDICES,
        categorical_action_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        enemy_set_k=ENEMY_SET_K,
        enemy_slot_dim=ENEMY_SLOT_DIM,
        enemy_set_start=e_start,
    )
    model = RecurrentActorCritic.from_spec(env_spec, rl_cfg)
    params = model.init_params(jax.random.key(42))
    assert params.enemy_attn is not None
    assert params.enc_w1.shape == (width - ENEMY_SET_DIM, 16)

    # Construct an observation with 5 distinct visible enemies and 3 empty slots.
    rng = np.random.default_rng(7)
    base_obs = rng.normal(0.0, 0.5, size=(2, width)).astype(np.float32)
    slots = np.zeros((2, ENEMY_SET_K, ENEMY_SLOT_DIM), dtype=np.float32)
    for b in range(2):
        for k in range(5):
            slots[b, k, 0] = 1.0
            slots[b, k, 1:] = rng.uniform(-0.9, 0.9, size=(ENEMY_SLOT_DIM - 1,))
    base_obs[:, e_start:e_end] = slots.reshape(2, ENEMY_SET_DIM)

    # Shuffle the enemy slots (interleaving present and empty slots).
    perm = np.array([6, 2, 0, 7, 4, 1, 5, 3])
    shuf_obs = base_obs.copy()
    shuf_obs[:, e_start:e_end] = slots[:, perm, :].reshape(2, ENEMY_SET_DIM)

    # Update ObsNorm with non-zero mean/var to verify enemy slots stay raw and permutation-invariant.
    obs_stats = init_running_stats((width,))
    obs_stats = update_running_stats(obs_stats, jnp.asarray(base_obs))
    obs_stats = update_running_stats(obs_stats, jnp.asarray(base_obs * 2.0 + 0.3))

    norm_a = model._norm_obs(jnp.asarray(base_obs), obs_stats)
    norm_b = model._norm_obs(jnp.asarray(shuf_obs), obs_stats)
    # Present flags stay strictly 0.0 / 1.0 (never shifted by ObsNorm).
    np.testing.assert_array_equal(np.asarray(norm_a[:, e_start:e_end]), base_obs[:, e_start:e_end])

    enc_a = model.encode(params, norm_a)
    enc_b = model.encode(params, norm_b)
    np.testing.assert_allclose(np.asarray(enc_a), np.asarray(enc_b), atol=1e-5)

    # Save & reload checkpoint and verify policy logits are permutation-invariant and match arbitrary-K override.
    train_state = init_train_state(
        jax.random.key(42),
        env_spec,
        lambda key, params: (jnp.zeros(1), jnp.zeros((2, width), dtype=jnp.float32)),
        None,
        rl_cfg,
    )
    train_state = train_state._replace(params=params, obs_stats=obs_stats)
    ckpt = save_core_checkpoint(
        tmp_path / "attn_ckpt",
        train_state,
        level="level0",
        obs_dim=width,
        action_dim=FLAT_ACTION_DIM,
        config=CoreTrainConfig(num_rays=rays, hidden_dim=16),
        step=1,
        prng_key=jax.random.key(1),
        extra_meta={
            "obs_layout_version": OBS_LAYOUT_VERSION,
            "action_dist": "hybrid_bernoulli",
            "binary_action_indices": list(FLAT_BINARY_ACTION_INDICES),
            "categorical_action_slices": [list(s) for s in FLAT_CATEGORICAL_ACTION_SLICES],
            "enemy_set_k": ENEMY_SET_K,
            "enemy_slot_dim": ENEMY_SLOT_DIM,
            "enemy_set_start": e_start,
        },
    )
    loaded = load_core_policy(ckpt)
    _, _, logits_a = loaded.act_fn(jnp.asarray(base_obs), deterministic=True)
    _, _, logits_b = loaded.act_fn(jnp.asarray(shuf_obs), deterministic=True)
    np.testing.assert_allclose(np.asarray(logits_a), np.asarray(logits_b), atol=1e-5)

    # Arbitrary-K live inference (e.g. K=20 slots with the same 5 enemies + 15 empty slots) matches K=8 identically.
    slots_20 = np.zeros((2, 20, ENEMY_SLOT_DIM), dtype=np.float32)
    slots_20[:, [0, 4, 9, 13, 19], :] = slots[:, :5, :]
    _, _, logits_20 = loaded.act_fn(jnp.asarray(base_obs), deterministic=True, enemy_slots=jnp.asarray(slots_20))
    np.testing.assert_allclose(np.asarray(logits_20), np.asarray(logits_a), atol=1e-5)

    # Zero visible enemies emits strictly zero attention context (no NaNs).
    zero_ctx = encode_enemy_set(
        params.enemy_attn,
        jnp.ones((2, 16), dtype=jnp.float32),
        jnp.zeros((2, 8, ENEMY_SLOT_DIM), dtype=jnp.float32),
    )
    np.testing.assert_array_equal(np.asarray(zero_ctx), np.zeros((2, 32), dtype=jnp.float32))


def test_uncapped_tanh_count_and_distant_sniper_alongside_closer_enemies() -> None:
    """vis_enemies_count_norm uses uncapped tanh(count / 4.0) and distant facing sniper appears with closer foes."""
    counts = [0, 1, 2, 10, 30]
    vals = [float(jnp.tanh(jnp.float32(c) / jnp.float32(ENEMY_COUNT_TANH_SCALE))) for c in counts]
    assert vals[0] == 0.0
    assert all(a < b for a, b in itertools.pairwise(vals))
    assert vals[3] < vals[4] < 1.0

    # 8-agent bucket (6 active + 2 inactive): agent 0 (Security) faces +X; 3 closer enemies (pistols facing away) +
    # 1 distant sniper facing directly at agent 0 + 1 occluded enemy (must NOT appear).
    spec = default_training_map_spec(num_agents=8, num_rays=0, enable_rays=False)
    state, _ = sim_reset(jax.random.PRNGKey(99), spec.tables, spec.config, batch_size=1)
    wt = spec.tables.weapon_tables
    dmg_np = np.asarray(wt.base_damage)
    pellets_np = np.ones_like(dmg_np) if wt.pellets is None else np.asarray(wt.pellets)
    range_np = np.asarray(wt.falloff_end)
    pistol_wid = int(np.argmin(dmg_np * pellets_np + range_np * 1e-3))
    sniper_wid = int(np.argmax(dmg_np * 10.0 + range_np))

    pos = jnp.asarray(
        [
            [
                [0.0, 0.0, 0.0],
                [150.0, 20.0, 0.0],
                [200.0, -20.0, 0.0],
                [250.0, 10.0, 0.0],
                [1200.0, 0.0, 0.0],
                [300.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 0.0, 0.0, 0.0, 180.0, 180.0, 0.0, 0.0]], dtype=jnp.float32)
    team = jnp.asarray([[1, 2, 2, 2, 2, 2, 0, 0]], dtype=jnp.int8)
    wid = jnp.asarray(
        [[pistol_wid, pistol_wid, pistol_wid, pistol_wid, sniper_wid, sniper_wid, -1, -1]], dtype=jnp.int32
    )
    active = jnp.asarray([[True, True, True, True, True, True, False, False]], dtype=jnp.bool_)
    sight = jnp.zeros((1, 8, 8), dtype=jnp.bool_).at[0, 0, 1:5].set(True)

    st = state._replace(
        agents=state.agents._replace(
            pos=pos,
            yaw=yaw,
            team=team,
            alive=active,
            active_mask=active,
            weapon=state.agents.weapon._replace(weapon_id=wid),
        ),
        perception=state.perception._replace(sight_matrix=sight),
    )
    obs = np.asarray(build_obs(st, spec.config, max_ticks=100, tables=spec.tables))[0, 0]
    np.testing.assert_allclose(obs[34], np.tanh(4.0 / 4.0), atol=1e-5)

    e_start = BASE_OBS_DIM
    slots = obs[e_start : e_start + ENEMY_SET_DIM].reshape(ENEMY_SET_K, ENEMY_SLOT_DIM)
    np.testing.assert_allclose(slots[:4, 0], np.ones(4), atol=1e-6)
    np.testing.assert_array_equal(slots[4:, :], np.zeros((ENEMY_SET_K - 4, ENEMY_SLOT_DIM), dtype=np.float32))
    assert float(slots[3, 8]) == pytest.approx(1.0, abs=1e-4)
    assert float(slots[0, 8]) < -0.9
    assert float(slots[0, 9]) == pytest.approx(1.0)
    assert float(slots[3, 9]) == pytest.approx(1.0)
    assert float(slots[3, 10]) > float(slots[0, 10])
    assert float(slots[3, 11]) > float(slots[0, 11])


def test_legacy_v7_v6_v5_models_receive_clip_n_over_16_counts_from_v8_obs() -> None:
    """Every layout < 8 projection restores both vis_enemies_count_norm and vis_allies_count_norm to clip(n/16,0,1)."""
    num_rays = 8
    caps = BucketCaps(rays=num_rays)
    full_v8 = obs_dim(caps)
    l0_v8 = l0_obs_dim(caps)
    delta = ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM
    l0_v7 = l0_v8 - delta
    l0_v5 = l0_v7 - COOKING_OBS_DIM
    l0_v6 = l0_v5 + ORDNANCE_STOCK_OBS_DIM
    v8_allies_idx = (
        BASE_OBS_DIM + num_rays * 3 + ENEMY_SET_DIM + OBJECTIVE_OBS_DIM + HEARING_OBS_DIM + WEAPON_OBS_DIM + 1
    )
    v7_allies_idx = (
        BASE_OBS_DIM + num_rays * 3 + LEGACY_V7_ENEMY_OBS_DIM + OBJECTIVE_OBS_DIM + HEARING_OBS_DIM + WEAPON_OBS_DIM + 1
    )

    counts = (1, 2, 5, 16)
    obs_v8 = np.zeros((len(counts), full_v8), dtype=np.float32)
    for i, n in enumerate(counts):
        tanh_val = float(np.tanh(n / ENEMY_COUNT_TANH_SCALE))
        obs_v8[i, OBS_VIS_ENEMIES_COUNT_IDX] = tanh_val
        obs_v8[i, v8_allies_idx] = tanh_val

    expected = np.asarray([min(n / 16.0, 1.0) for n in counts], dtype=np.float32)
    for layout_ver, target_dim in (
        (LEGACY_V7_OBS_LAYOUT_VERSION, l0_v7),
        (LEGACY_V6_OBS_LAYOUT_VERSION, l0_v6),
        (LEGACY_OBS_LAYOUT_VERSION, l0_v5),
    ):
        aligned = np.asarray(_align_lower_obs(jnp.asarray(obs_v8), target_dim, obs_layout_version=layout_ver))
        assert aligned.shape == (len(counts), target_dim)
        np.testing.assert_allclose(aligned[:, OBS_VIS_ENEMIES_COUNT_IDX], expected, atol=1e-5)
        np.testing.assert_allclose(aligned[:, v7_allies_idx], expected, atol=1e-5)


def test_shotgun_pellets_15000_range_scale_and_launcher_props() -> None:
    """Verify shotgun whole-shot damage, 15000u range scale, and theater launcher property tables."""
    assert ENEMY_SLOT_DIM == 14
    assert ENEMY_SET_DIM == 8 * 14 == 112
    assert ENEMY_WEAPON_RANGE_SCALE == 15000.0

    spec = default_training_map_spec(num_agents=8, num_rays=0, enable_rays=False)
    wt = spec.tables.weapon_tables
    assert isinstance(wt, BallisticsTables)
    assert wt.pellets is not None
    lt = wt.launcher_tables
    assert isinstance(lt, LauncherTables)

    pellets_np = np.asarray(wt.pellets)
    shotgun_indices = np.where(pellets_np > 1.0)[0]
    assert len(shotgun_indices) > 0
    sg_i = int(shotgun_indices[0])
    props_np = np.asarray(enemy_weapon_props_for_tables(wt))
    expected_sg_dmg = math.tanh(float(wt.base_damage[sg_i]) * float(pellets_np[sg_i]) / 100.0)
    single_pellet_dmg = math.tanh(float(wt.base_damage[sg_i]) / 100.0)
    assert float(props_np[sg_i, 0]) == pytest.approx(expected_sg_dmg, abs=1e-5)
    assert float(props_np[sg_i, 0]) > single_pellet_dmg + 0.1
    assert float(props_np[sg_i, 1]) == pytest.approx(math.tanh(float(wt.falloff_end[sg_i]) / 15000.0), abs=1e-5)

    l_props = np.asarray(enemy_launcher_props_for_tables(lt))
    rocket_rows = np.where(np.asarray(lt.blast_damage) >= 200.0)[0]
    assert len(rocket_rows) > 0
    rk_i = int(rocket_rows[0])
    assert float(l_props[rk_i, 0]) == pytest.approx(math.tanh(float(lt.blast_damage[rk_i]) / 100.0), abs=1e-5)
    assert float(l_props[rk_i, 1]) > 0.3
    assert float(l_props[rk_i, 3]) == pytest.approx(math.tanh(float(lt.clip_rounds[rk_i]) / 30.0), abs=1e-5)


def test_enemy_weapon_known_launchers_and_random_blanking_dropout() -> None:
    """Verify weapon_known flag, launcher slot stats, ORD_ROCKET fallback, and random weapon-blanking dropout."""
    spec = default_training_map_spec(num_agents=8, num_rays=0, enable_rays=False)
    wt = spec.tables.weapon_tables
    assert isinstance(wt, BallisticsTables)
    assert wt.pellets is not None
    lt = wt.launcher_tables
    assert isinstance(lt, LauncherTables)
    num_firearms = int(wt.base_damage.shape[0])
    sg_i = int(np.where(np.asarray(wt.pellets) > 1.0)[0][0])
    rk_i = int(np.where(np.asarray(lt.blast_damage) >= 200.0)[0][0])
    props_np = np.asarray(enemy_weapon_props_for_tables(wt))
    l_props = np.asarray(enemy_launcher_props_for_tables(lt))

    state, _ = sim_reset(jax.random.PRNGKey(123), spec.tables, spec.config, batch_size=1)
    pos = jnp.asarray(
        [
            [
                [0.0, 0.0, 0.0],
                [150.0, 0.0, 0.0],
                [250.0, 0.0, 0.0],
                [350.0, 0.0, 0.0],
                [450.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ],
        dtype=jnp.float32,
    )
    team = jnp.asarray([[1, 2, 2, 2, 2, 0, 0, 0]], dtype=jnp.int8)
    active = jnp.asarray([[True, True, True, True, True, False, False, False]], dtype=jnp.bool_)
    wid = jnp.asarray([[0, sg_i, -1, num_firearms + rk_i, -1, -1, -1, -1]], dtype=jnp.int32)
    ord_stock = jnp.zeros_like(state.agents.ordnance_stock).at[0, 4, ORD_ROCKET].set(jnp.int16(1))
    sight = jnp.zeros((1, 8, 8), dtype=jnp.bool_).at[0, 0, 1:5].set(True)
    st = state._replace(
        agents=state.agents._replace(
            pos=pos,
            team=team,
            alive=active,
            active_mask=active,
            ordnance_stock=ord_stock,
            weapon=state.agents.weapon._replace(weapon_id=wid),
        ),
        perception=state.perception._replace(sight_matrix=sight),
    )

    obs_det = np.asarray(build_obs(st, spec.config, max_ticks=100, tables=spec.tables))[0, 0]
    slots = obs_det[BASE_OBS_DIM : BASE_OBS_DIM + ENEMY_SET_DIM].reshape(ENEMY_SET_K, ENEMY_SLOT_DIM)
    assert float(slots[0, 9]) == pytest.approx(1.0)
    np.testing.assert_allclose(slots[0, 10:14], props_np[sg_i], atol=1e-5)
    assert float(slots[1, 9]) == pytest.approx(0.0)
    np.testing.assert_array_equal(slots[1, 10:14], np.zeros(4, dtype=np.float32))
    assert float(slots[2, 9]) == pytest.approx(1.0)
    np.testing.assert_allclose(slots[2, 10:14], l_props[rk_i], atol=1e-5)
    assert float(slots[3, 9]) == pytest.approx(1.0)
    assert float(slots[3, 10]) > 0.9

    cfg_drop = replace(spec.config, enemy_weapon_unknown_prob=1.0)
    obs_drop = np.asarray(build_obs(st, cfg_drop, max_ticks=100, tables=spec.tables))[0, 0]
    slots_drop = obs_drop[BASE_OBS_DIM : BASE_OBS_DIM + ENEMY_SET_DIM].reshape(ENEMY_SET_K, ENEMY_SLOT_DIM)
    np.testing.assert_allclose(slots_drop[:4, 0], np.ones(4), atol=1e-6)
    np.testing.assert_array_equal(slots_drop[:4, 9:14], np.zeros((4, 5), dtype=np.float32))
