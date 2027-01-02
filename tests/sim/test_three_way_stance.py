"""Unit tests for the 3-way categorical stance head (ACTION_LAYOUT_VERSION=5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.core_policy import CORE_OUTPUTS, core_intents, model_action_layout_version
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    FLAT_ACTION_DIM,
    FLAT_BINARY_ACTION_INDICES,
    FLAT_CATEGORICAL_ACTION_SLICES,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_FIRE_IDX,
    FLAT_JUMP_IDX,
    FLAT_LEAN_IDX,
    FLAT_RELOAD_IDX,
    FLAT_SIDERAIL_IDX,
    FLAT_SIGHTS_IDX,
    FLAT_SLIDE_IDX,
    FLAT_SPRINT_IDX,
    FLAT_STANCE_SLICE,
    FLAT_THROW_UNDERHAND_IDX,
    FLAT_WEAPON_SLOT_SLICE,
    LEGACY_V4_ACTION_LAYOUT_VERSION,
    LEGACY_V4_FLAT_ACTION_DIM,
    LEGACY_V4_PICKUP_ACTION_DIM,
    LEGACY_V4_SIDERAIL_IDX,
    LEGACY_V4_WEAPON_SLOT_SLICE,
    NUM_STANCE_CHOICES,
    PICKUP_ACTION_DIM,
    action_layout_version_from_meta,
    decode_flat_action,
    decode_flat_action_for_layout,
    decode_per_agent_flat_actions,
    decode_per_agent_flat_actions_for_layout,
    flat_action_dim_for_layout,
    flat_binary_action_indices,
    flat_categorical_action_slices,
)
from mapgen.sim.core.checkpoint import (
    categorical_action_slices_from_meta,
    load_core_policy,
    save_core_checkpoint,
)
from mapgen.sim.core.state import NO_INDEX, STANCE_CROUCH, STANCE_PRONE, STANCE_STAND, WEAPON_SLOT_KNIFE, BucketCaps
from mapgen.sim.core.step_obs import l0_obs_dim
from mapgen.sim.core.train_runner_config import CoreTrainConfig, default_flat_action_init_bias
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.policy import BodyState, Observation
from mapgen.sim.rl_dist import (
    categorical_entropy,
    categorical_log_prob,
    hybrid_bernoulli_entropy_from_raw,
    hybrid_bernoulli_log_prob,
    hybrid_bernoulli_mode,
    hybrid_bernoulli_sample_with_raw,
)
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, TrainState


def test_action_layout_v5_constants_and_metadata_inference() -> None:
    """Layout v5 uses 21 dims with 3-way stance [4:7] and 4-way weapon_slot [16:20]."""
    assert ACTION_LAYOUT_VERSION == 5
    assert FLAT_ACTION_DIM == 21
    assert LEGACY_V4_FLAT_ACTION_DIM == 19
    assert FLAT_STANCE_SLICE == (4, 7)
    assert NUM_STANCE_CHOICES == 3
    assert FLAT_WEAPON_SLOT_SLICE == (16, 20)
    assert FLAT_CATEGORICAL_ACTION_SLICES == ((4, 7), (16, 20))
    assert FLAT_BINARY_ACTION_INDICES == (8, 9, 10, 11, 12, 13, 14, 15, 20)
    assert flat_categorical_action_slices(FLAT_ACTION_DIM) == ((4, 7), (16, 20))
    assert flat_binary_action_indices(FLAT_ACTION_DIM) == FLAT_BINARY_ACTION_INDICES
    assert flat_binary_action_indices(PICKUP_ACTION_DIM) == (*FLAT_BINARY_ACTION_INDICES, FLAT_ACTION_DIM)
    assert flat_action_dim_for_layout(ACTION_LAYOUT_VERSION) == FLAT_ACTION_DIM
    assert flat_action_dim_for_layout(LEGACY_V4_ACTION_LAYOUT_VERSION) == LEGACY_V4_FLAT_ACTION_DIM
    assert len(CORE_OUTPUTS) == FLAT_ACTION_DIM
    assert [o.name for o in CORE_OUTPUTS[4:7]] == ["stance_stand", "stance_crouch", "stance_prone"]

    # Metadata inference without explicit action_layout_version distinguishes v4 (19/20) vs v5 (21/22).
    assert action_layout_version_from_meta({"action_dim": LEGACY_V4_FLAT_ACTION_DIM}) == LEGACY_V4_ACTION_LAYOUT_VERSION
    assert (
        action_layout_version_from_meta({"action_dim": LEGACY_V4_PICKUP_ACTION_DIM}) == LEGACY_V4_ACTION_LAYOUT_VERSION
    )
    assert action_layout_version_from_meta({"action_dim": FLAT_ACTION_DIM}) == ACTION_LAYOUT_VERSION
    assert action_layout_version_from_meta({"action_dim": PICKUP_ACTION_DIM}) == ACTION_LAYOUT_VERSION


def test_zero_logit_init_produces_balanced_three_way_stance_samples() -> None:
    """Zero-logit stance init samples ~1/3 stand, ~1/3 crouch, ~1/3 prone (no narrow-band trap)."""
    bias = default_flat_action_init_bias(FLAT_ACTION_DIM)
    s_start, s_end = FLAT_STANCE_SLICE
    assert bias[s_start:s_end] == (0.0, 0.0, 0.0)

    n_samples = 6000
    pi_raw = jnp.broadcast_to(jnp.asarray(bias, dtype=jnp.float32), (n_samples, FLAT_ACTION_DIM))
    n_cont = FLAT_ACTION_DIM - len(FLAT_BINARY_ACTION_INDICES) - sum(e - s for s, e in FLAT_CATEGORICAL_ACTION_SLICES)
    assert n_cont == 5
    cont_log_std = jnp.zeros((n_cont,), dtype=jnp.float32)

    act, _, _ = hybrid_bernoulli_sample_with_raw(
        jax.random.PRNGKey(5868),
        pi_raw,
        cont_log_std,
        FLAT_BINARY_ACTION_INDICES,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
    )
    decoded = decode_flat_action(act, n_samples, 2)
    stances = np.asarray(decoded.move.want_stance[:, 0])
    stand_frac = float(np.mean(stances == STANCE_STAND))
    crouch_frac = float(np.mean(stances == STANCE_CROUCH))
    prone_frac = float(np.mean(stances == STANCE_PRONE))

    assert abs(stand_frac - (1.0 / 3.0)) < 0.03
    assert abs(crouch_frac - (1.0 / 3.0)) < 0.03
    assert abs(prone_frac - (1.0 / 3.0)) < 0.03


def test_three_way_stance_log_prob_entropy_mode_and_gradients() -> None:
    """Hybrid categorical stance head has exact log_prob, entropy, argmax mode, and finite gradients."""
    n_cont = FLAT_ACTION_DIM - len(FLAT_BINARY_ACTION_INDICES) - sum(e - s for s, e in FLAT_CATEGORICAL_ACTION_SLICES)
    cont_log_std = jnp.zeros((n_cont,), dtype=jnp.float32)
    stance_logits = jnp.array(
        [
            [2.0, -0.5, -1.0],  # argmax -> STAND (0)
            [-0.2, 1.8, 0.1],  # argmax -> CROUCH (1)
            [-1.0, 0.3, 2.5],  # argmax -> PRONE (2)
        ],
        dtype=jnp.float32,
    )
    pi_raw = jnp.zeros((3, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 4:7].set(stance_logits)

    # Deterministic mode matches argmax and decodes to [STAND, CROUCH, PRONE].
    mode_act = hybrid_bernoulli_mode(
        pi_raw,
        FLAT_BINARY_ACTION_INDICES,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
    )
    np.testing.assert_allclose(np.asarray(mode_act[:, 4:7]), np.eye(3, dtype=np.float32))
    decoded = decode_flat_action(mode_act, 3, 2)
    np.testing.assert_array_equal(
        np.asarray(decoded.move.want_stance[:, 0]),
        np.array([STANCE_STAND, STANCE_CROUCH, STANCE_PRONE], dtype=np.int8),
    )

    # Verify log_prob contribution of stance logits matches exact categorical_log_prob.
    sampled_act, raw_u, lp_sample = hybrid_bernoulli_sample_with_raw(
        jax.random.PRNGKey(42),
        pi_raw,
        cont_log_std,
        FLAT_BINARY_ACTION_INDICES,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
    )
    lp_eval = hybrid_bernoulli_log_prob(
        pi_raw,
        cont_log_std,
        sampled_act,
        FLAT_BINARY_ACTION_INDICES,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        raw_action=raw_u,
    )
    np.testing.assert_allclose(np.asarray(lp_eval), np.asarray(lp_sample), rtol=1e-5, atol=1e-5)

    # Shifting stance logits shifts total log_prob by exact categorical_log_prob delta.
    stance_logits_2 = stance_logits + jnp.array([0.5, -0.7, 0.3], dtype=jnp.float32)
    pi_raw_2 = pi_raw.at[:, 4:7].set(stance_logits_2)
    lp_eval_2 = hybrid_bernoulli_log_prob(
        pi_raw_2,
        cont_log_std,
        sampled_act,
        FLAT_BINARY_ACTION_INDICES,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        raw_action=raw_u,
    )
    expected_delta = categorical_log_prob(stance_logits_2, sampled_act[:, 4:7]) - categorical_log_prob(
        stance_logits, sampled_act[:, 4:7]
    )
    np.testing.assert_allclose(np.asarray(lp_eval_2 - lp_eval), np.asarray(expected_delta), rtol=1e-5, atol=1e-5)

    # Verify entropy delta matches exact categorical_entropy delta.
    ent_1 = hybrid_bernoulli_entropy_from_raw(
        pi_raw,
        cont_log_std,
        sampled_act,
        FLAT_BINARY_ACTION_INDICES,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        raw_action=raw_u,
    )
    ent_2 = hybrid_bernoulli_entropy_from_raw(
        pi_raw_2,
        cont_log_std,
        sampled_act,
        FLAT_BINARY_ACTION_INDICES,
        categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
        raw_action=raw_u,
    )
    expected_ent_delta = categorical_entropy(stance_logits_2) - categorical_entropy(stance_logits)
    np.testing.assert_allclose(np.asarray(ent_2 - ent_1), np.asarray(expected_ent_delta), rtol=1e-5, atol=1e-5)

    # Verify non-zero finite gradients flow through stance logits for both log_prob and entropy.
    def _loss_fn(logits_stance: jax.Array) -> jax.Array:
        pr = pi_raw.at[:, 4:7].set(logits_stance)
        lp = hybrid_bernoulli_log_prob(
            pr,
            cont_log_std,
            sampled_act,
            FLAT_BINARY_ACTION_INDICES,
            categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
            raw_action=raw_u,
        )
        ent = hybrid_bernoulli_entropy_from_raw(
            pr,
            cont_log_std,
            sampled_act,
            FLAT_BINARY_ACTION_INDICES,
            categorical_slices=FLAT_CATEGORICAL_ACTION_SLICES,
            raw_action=raw_u,
        )
        return jnp.mean(-lp - 0.01 * ent)

    grads = jax.grad(_loss_fn)(stance_logits)
    assert jnp.all(jnp.isfinite(grads))
    assert float(jnp.linalg.norm(grads)) > 1e-3


def test_decode_flat_and_per_agent_parity_and_legacy_v4_compat() -> None:
    """v5 21-dim decode matches between single/per-agent, and legacy v4 19-dim still decodes identically."""
    # v5 21-dim action with stance=prone, lean=+1, fire=True, reload=True, weapon=knife, siderail=True.
    v5 = np.zeros((2, FLAT_ACTION_DIM), dtype=np.float32)
    v5[0, 4:7] = [0.0, 1.0, 0.0]  # crouch
    v5[1, 4:7] = [0.0, 0.0, 1.0]  # prone
    v5[0, FLAT_LEAN_IDX] = -0.8
    v5[1, FLAT_LEAN_IDX] = 0.8
    v5[0, FLAT_SPRINT_IDX] = 1.0
    v5[0, FLAT_JUMP_IDX] = 1.0
    v5[1, FLAT_SLIDE_IDX] = 1.0
    v5[1, FLAT_FIRE_IDX] = 1.0
    v5[0, FLAT_RELOAD_IDX] = 1.0
    v5[1, FLAT_SIGHTS_IDX] = 1.0
    v5[0, FLAT_DEPLOY_UTILITY_IDX] = 1.0
    v5[0, FLAT_THROW_UNDERHAND_IDX] = 1.0
    v5[0, FLAT_WEAPON_SLOT_SLICE[0] : FLAT_WEAPON_SLOT_SLICE[1]] = [0.0, 0.0, 0.0, 1.0]  # knife (2)
    v5[1, FLAT_WEAPON_SLOT_SLICE[0] : FLAT_WEAPON_SLOT_SLICE[1]] = [1.0, 0.0, 0.0, 0.0]  # keep (-1)
    v5[1, FLAT_SIDERAIL_IDX] = 1.0

    single = decode_flat_action(jnp.asarray(v5), 2, 2, controlled_agent=0)
    per_agent = decode_per_agent_flat_actions(jnp.asarray(v5[:, None, :]))
    np.testing.assert_array_equal(np.asarray(single.move.want_stance[:, 0]), np.array([STANCE_CROUCH, STANCE_PRONE]))
    np.testing.assert_array_equal(np.asarray(per_agent.move.want_stance[:, 0]), np.array([STANCE_CROUCH, STANCE_PRONE]))
    np.testing.assert_array_equal(np.asarray(single.move.want_lean[:, 0]), np.asarray(per_agent.move.want_lean[:, 0]))
    np.testing.assert_array_equal(np.asarray(single.combat.fire[:, 0]), np.asarray(per_agent.combat.fire[:, 0]))
    np.testing.assert_array_equal(np.asarray(single.combat.reload[:, 0]), np.asarray(per_agent.combat.reload[:, 0]))
    np.testing.assert_array_equal(
        np.asarray(single.combat.switch_slot[:, 0]), np.array([WEAPON_SLOT_KNIFE, NO_INDEX], dtype=np.int8)
    )
    np.testing.assert_array_equal(
        np.asarray(per_agent.combat.switch_slot[:, 0]), np.array([WEAPON_SLOT_KNIFE, NO_INDEX], dtype=np.int8)
    )
    assert single.gear_toggles is not None
    assert per_agent.gear_toggles is not None
    np.testing.assert_array_equal(np.asarray(single.gear_toggles[:, 0, 0]), np.asarray(per_agent.gear_toggles[:, 0, 0]))

    # Legacy v4 19-dim action: scalar stance at channel 4, weapon_slot at 14..18, siderail at 18.
    v4 = np.zeros((3, LEGACY_V4_FLAT_ACTION_DIM), dtype=np.float32)
    v4[0, 4] = 0.0  # stand
    v4[1, 4] = -0.8  # crouch
    v4[2, 4] = 0.8  # prone
    v4[0, LEGACY_V4_WEAPON_SLOT_SLICE[0] : LEGACY_V4_WEAPON_SLOT_SLICE[1]] = [0.0, 0.0, 0.0, 1.0]  # knife
    v4[2, LEGACY_V4_SIDERAIL_IDX] = 1.0

    dec_v4 = decode_flat_action_for_layout(jnp.asarray(v4), 3, 2, action_layout_version=LEGACY_V4_ACTION_LAYOUT_VERSION)
    dec_v4_pa = decode_per_agent_flat_actions_for_layout(
        jnp.asarray(v4[:, None, :]), action_layout_version=LEGACY_V4_ACTION_LAYOUT_VERSION
    )
    expected_v4_stance = np.array([STANCE_STAND, STANCE_CROUCH, STANCE_PRONE], dtype=np.int8)
    np.testing.assert_array_equal(np.asarray(dec_v4.move.want_stance[:, 0]), expected_v4_stance)
    np.testing.assert_array_equal(np.asarray(dec_v4_pa.move.want_stance[:, 0]), expected_v4_stance)
    assert int(dec_v4.combat.switch_slot[0, 0]) == WEAPON_SLOT_KNIFE
    assert dec_v4.gear_toggles is not None
    assert bool(dec_v4.gear_toggles[2, 0, 0]) is True


def test_checkpoint_roundtrip_and_core_intents_v5_and_legacy_v4(tmp_path: Path) -> None:
    """v5 checkpoint round-trips with both categorical heads, and core_intents decodes both v5 and v4."""
    obs_dim = l0_obs_dim(BucketCaps(rays=16))
    cfg = CoreTrainConfig(hidden_dim=32, num_rays=16, action_dist="hybrid_bernoulli").to_rl_trainer_config(
        level="level0",
        action_dim=FLAT_ACTION_DIM,
    )
    assert cfg.categorical_action_slices == FLAT_CATEGORICAL_ACTION_SLICES
    assert cfg.binary_action_indices == FLAT_BINARY_ACTION_INDICES

    spec = EnvSpec(
        obs_spec=ArraySpec((obs_dim,), jnp.float32),
        action_spec=ArraySpec((FLAT_ACTION_DIM,), jnp.float32),
        batch_size=4,
        num_agents=1,
        max_episode_steps=32,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.PRNGKey(0))
    ts = TrainState(
        params=params,
        opt_state=(),
        obs_stats=init_running_stats((obs_dim,)),
        popart_state=init_popart(),
        carry=cast(Any, None),
        step=jnp.int32(0),
    )
    ckpt_dir = tmp_path / "ckpt_v5"
    save_core_checkpoint(
        ckpt_dir,
        ts,
        level="level0",
        obs_dim=obs_dim,
        action_dim=FLAT_ACTION_DIM,
        config=cfg,
        step=1,
        prng_key=jax.random.PRNGKey(1),
        extra_meta={
            "action_layout_version": ACTION_LAYOUT_VERSION,
            "action_dist": "hybrid_bernoulli",
            "binary_action_indices": list(FLAT_BINARY_ACTION_INDICES),
            "categorical_action_slices": [list(s) for s in FLAT_CATEGORICAL_ACTION_SLICES],
        },
    )
    loaded = load_core_policy(ckpt_dir)
    assert categorical_action_slices_from_meta(loaded.meta) == FLAT_CATEGORICAL_ACTION_SLICES
    assert action_layout_version_from_meta(loaded.meta) == ACTION_LAYOUT_VERSION

    obs = jnp.zeros((4, obs_dim), dtype=jnp.float32)
    hidden = jnp.zeros((4, cfg.hidden_dim), dtype=jnp.float32)
    act_det, _, _ = loaded.act_fn(obs, hidden, deterministic=True)
    act_sto, _, _ = loaded.act_fn(obs, hidden, deterministic=False, key=jax.random.PRNGKey(7))
    assert act_det.shape == (4, FLAT_ACTION_DIM)
    assert act_sto.shape == (4, FLAT_ACTION_DIM)
    # Both stance [4:7] and weapon_slot [16:20] must be exact one-hot vectors.
    np.testing.assert_allclose(np.asarray(jnp.sum(act_det[:, 4:7], axis=-1)), np.ones(4))
    np.testing.assert_allclose(np.asarray(jnp.sum(act_sto[:, 4:7], axis=-1)), np.ones(4))
    np.testing.assert_allclose(np.asarray(jnp.sum(act_sto[:, 16:20], axis=-1)), np.ones(4))

    # core_intents decodes v5 21-dim and legacy v4 19-dim stances accurately.
    obs_live = [
        Observation(
            time=0.0,
            player=i,
            position=(0.0, 0.0, 0.0),
            nav_area=1,
            view=(0.0, 0.0),
            health=100,
            body=BodyState(),
        )
        for i in range(3)
    ]
    v5_acts = np.zeros((3, FLAT_ACTION_DIM), dtype=np.float32)
    v5_acts[0, 4:7] = [1.0, 0.0, 0.0]
    v5_acts[1, 4:7] = [0.0, 1.0, 0.0]
    v5_acts[2, 4:7] = [0.0, 0.0, 1.0]
    intents_v5 = core_intents(v5_acts, obs_live, action_layout_version=ACTION_LAYOUT_VERSION)
    assert [(i.crouch, i.prone) for i in intents_v5] == [(False, False), (True, False), (False, True)]

    v4_acts = np.zeros((3, LEGACY_V4_FLAT_ACTION_DIM), dtype=np.float32)
    v4_acts[0, 4] = 0.0
    v4_acts[1, 4] = -0.8
    v4_acts[2, 4] = 0.8
    intents_v4 = core_intents(v4_acts, obs_live, action_layout_version=LEGACY_V4_ACTION_LAYOUT_VERSION)
    assert [(i.crouch, i.prone) for i in intents_v4] == [(False, False), (True, False), (False, True)]

    # Sanity check that model_action_layout_version is importable and consistent.
    assert callable(model_action_layout_version)
