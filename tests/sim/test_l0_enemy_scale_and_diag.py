"""Focused unit tests for enemy-slot feature scaling, weapon-keep init bias, and firing/weapon exam diagnostics."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import core_policy
from mapgen.sim.core.adapters import FLAT_ACTION_DIM, FLAT_WEAPON_SLOT_SLICE
from mapgen.sim.core.checkpoint import (
    load_core_checkpoint,
    load_core_policy,
    save_core_checkpoint,
    scale_enemy_slot_features_from_meta,
)
from mapgen.sim.core.exams_metrics import (
    CoreExamConfig,
    CoreExamMetrics,
    _aggregate_exam_metrics,
    _ExamBatchOut,
    _metrics_from_batch_out,
    _tick_aim_and_reload_diagnostics,
    _tick_weapon_slot_counts,
)
from mapgen.sim.core.state import (
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    WEAPON_SLOT_PRIMARY,
    WEAPON_SLOT_SECONDARY,
    BucketCaps,
    init_empty_state,
)
from mapgen.sim.core.step import ENEMY_SET_K, ENEMY_SLOT_DIM
from mapgen.sim.core.step_actions import idle_sim_action
from mapgen.sim.core.train_runner_config import (
    CoreTrainConfig,
    _build_checkpoint_extra_meta,
    _build_run_info,
    default_flat_action_init_bias,
    default_training_map_spec,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_trainer_core import (
    ENEMY_SLOT_FEATURE_SCALES,
    RecurrentActorCritic,
    RecurrentPolicyState,
    RolloutCarry,
    TrainerConfig,
    TrainState,
    encode_enemy_set,
)


def _dummy_ac_and_params(
    *,
    obs_dim: int = 32 + ENEMY_SET_K * ENEMY_SLOT_DIM,
    action_dim: int = FLAT_ACTION_DIM,
    scale_enemy_slot_features: bool = False,
    action_init_bias: tuple[float, ...] | None = None,
) -> tuple[RecurrentActorCritic, Any]:
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=2,
        num_agents=1,
        max_episode_steps=8,
    )
    cfg = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        num_minibatches=1,
        num_epochs=1,
        enemy_set_k=ENEMY_SET_K,
        enemy_slot_dim=ENEMY_SLOT_DIM,
        enemy_set_start=32,
        scale_enemy_slot_features=scale_enemy_slot_features,
        action_init_bias=action_init_bias,
    )
    ac = RecurrentActorCritic.from_spec(spec, cfg)
    params = ac.init_params(jax.random.PRNGKey(7))
    return ac, params


def test_enemy_slot_feature_scales_layout_and_math() -> None:
    """ENEMY_SLOT_FEATURE_SCALES matches the 14-float enemy slot layout and scales slots cleanly."""
    assert len(ENEMY_SLOT_FEATURE_SCALES) == ENEMY_SLOT_DIM == 14
    expected = (
        1.0,  # 0: present
        1.0,  # 1: dir_fwd
        3.5,  # 2: dir_right
        9.0,  # 3: dir_up
        3.5,  # 4: dist_norm
        14.0,  # 5: yaw_err_norm
        14.0,  # 6: pitch_err_norm
        1.0,  # 7: stance_norm
        1.0,  # 8: facing_me_cos
        1.0,  # 9: weapon_known
        3.5,  # 10: weapon_damage_norm
        3.5,  # 11: weapon_range_norm
        3.5,  # 12: weapon_rof_norm
        3.5,  # 13: weapon_clip_norm
    )
    assert expected == ENEMY_SLOT_FEATURE_SCALES

    _, params = _dummy_ac_and_params(scale_enemy_slot_features=True)
    assert params.enemy_attn is not None

    self_embed = jax.random.normal(jax.random.PRNGKey(1), (3, 16), dtype=jnp.float32)
    slots = jnp.zeros((3, ENEMY_SET_K, ENEMY_SLOT_DIM), dtype=jnp.float32)
    # Populate 2 visible enemies in lane 0, 1 in lane 1, 0 in lane 2.
    slot_a = jnp.asarray([1.0, 0.9, 0.1, 0.05, 0.3, 0.04, -0.02, 0.0, 0.8, 1.0, 0.5, 0.4, 0.3, 0.6], dtype=jnp.float32)
    slot_b = jnp.asarray(
        [1.0, 0.8, -0.2, -0.03, 0.6, -0.05, 0.03, 0.5, -0.4, 1.0, 0.3, 0.2, 0.7, 0.5], dtype=jnp.float32
    )
    slots = slots.at[0, 0].set(slot_a).at[0, 3].set(slot_b).at[1, 2].set(slot_b)

    out_scaled = encode_enemy_set(params.enemy_attn, self_embed, slots, scale_enemy_slot_features=True)
    out_manual = encode_enemy_set(
        params.enemy_attn,
        self_embed,
        slots * jnp.asarray(ENEMY_SLOT_FEATURE_SCALES, dtype=jnp.float32),
        scale_enemy_slot_features=False,
    )
    out_unscaled = encode_enemy_set(params.enemy_attn, self_embed, slots, scale_enemy_slot_features=False)

    np.testing.assert_allclose(np.asarray(out_scaled), np.asarray(out_manual), atol=1e-6)
    # Empty lane (lane 2) stays strictly zero.
    np.testing.assert_allclose(np.asarray(out_scaled[2]), 0.0, atol=1e-7)
    # Scaling meaningfully changes active enemy representations vs raw unscaled slots.
    assert float(jnp.max(jnp.abs(out_scaled[:2] - out_unscaled[:2]))) > 1e-2

    # Permutation invariance holds with scaling enabled.
    perm = jnp.asarray([3, 7, 2, 0, 1, 5, 6, 4], dtype=jnp.int32)
    out_perm = encode_enemy_set(params.enemy_attn, self_embed, slots[:, perm, :], scale_enemy_slot_features=True)
    np.testing.assert_allclose(np.asarray(out_scaled), np.asarray(out_perm), atol=1e-6)

    # Mismatched slot width raises ValueError when scaling is enabled.
    with pytest.raises(ValueError, match="scale_enemy_slot_features requires enemy_slot_dim=14"):
        encode_enemy_set(
            params.enemy_attn,
            self_embed,
            jnp.zeros((3, ENEMY_SET_K, 10), dtype=jnp.float32),
            scale_enemy_slot_features=True,
        )


def test_scale_enemy_slot_features_checkpoint_and_config_roundtrip(tmp_path: Path) -> None:
    """scale_enemy_slot_features propagates through CoreTrainConfig, checkpoints, and policy loading."""
    assert core_policy.NETWORK_OPTIONS.get("scale_enemy_slot_features") == "scale_enemy_slot_features_from_meta"

    cfg_default = CoreTrainConfig()
    assert cfg_default.scale_enemy_slot_features is False
    assert cfg_default.to_rl_trainer_config(level="level0").scale_enemy_slot_features is False

    cfg_scaled = CoreTrainConfig(scale_enemy_slot_features=True, weapon_keep_init_bias=4.0)
    rl_cfg = cfg_scaled.to_rl_trainer_config(level="level0")
    assert rl_cfg.scale_enemy_slot_features is True
    assert rl_cfg.action_init_bias is not None
    assert rl_cfg.action_init_bias[FLAT_WEAPON_SLOT_SLICE[0]] == pytest.approx(4.0)

    map_spec = default_training_map_spec()
    extra = _build_checkpoint_extra_meta(
        [map_spec],
        stride=1,
        max_ticks=64,
        level="level0",
        cfg=cfg_scaled,
    )
    assert extra["scale_enemy_slot_features"] is True
    run_info = _build_run_info(
        "level0",
        [map_spec],
        cfg_scaled,
        stride=1,
        map_digest="abc",
        map_digests={map_spec.map_name: "abc"},
        resolved_npc=None,
    )
    assert run_info["scale_enemy_slot_features"] is True
    assert run_info["weapon_keep_init_bias"] == pytest.approx(4.0)

    # Save and reload a checkpoint with scale_enemy_slot_features=True and verify parity + mismatch rejection.
    obs_dim = 32 + ENEMY_SET_K * ENEMY_SLOT_DIM
    ac, params = _dummy_ac_and_params(obs_dim=obs_dim, scale_enemy_slot_features=True)
    obs_stats = init_running_stats((obs_dim,))
    carry = RolloutCarry(
        env_state=jnp.zeros((1,), dtype=jnp.float32),
        obs=jnp.zeros((1, obs_dim), dtype=jnp.float32),
        policy_state=RecurrentPolicyState(
            hidden=jnp.zeros((1, 16), dtype=jnp.float32),
            prev_done=jnp.zeros((1,), dtype=jnp.bool_),
        ),
    )
    ts = TrainState(
        params=params,
        opt_state=(),
        obs_stats=obs_stats,
        popart_state=init_popart(),
        carry=carry,
        step=jnp.int32(5),
    )
    ckpt_dir = tmp_path / "ckpt_scaled"
    save_core_checkpoint(
        ckpt_dir,
        ts,
        level="level0",
        obs_dim=obs_dim,
        action_dim=FLAT_ACTION_DIM,
        config=ac.config,
        step=5,
        prng_key=jax.random.PRNGKey(0),
        extra_meta={"scale_enemy_slot_features": True},
    )
    loaded_pol = load_core_policy(ckpt_dir)
    assert scale_enemy_slot_features_from_meta(loaded_pol.meta) is True
    assert "scale_enemy_slot_features" in loaded_pol.meta["required_features"]

    # Loaded policy act_fn matches RecurrentActorCritic forward pass with scale_enemy_slot_features=True.
    test_obs = jnp.zeros((2, obs_dim), dtype=jnp.float32)
    test_obs = test_obs.at[:, :32].set(0.25)
    test_obs = test_obs.at[:, 32].set(1.0).at[:, 32 + 5].set(0.05).at[:, 32 + 6].set(-0.04)
    act_loaded, _, _ = loaded_pol.act_fn(test_obs, deterministic=True)
    normed = ac._norm_obs(test_obs, obs_stats)
    enc = ac.encode(params, normed)
    _, feat = ac.gru_step(params.gru, jnp.zeros((2, 16), dtype=jnp.float32), enc, jnp.zeros((2,), dtype=jnp.bool_))
    expected_act = jnp.tanh(ac._pi_raw(params, feat))
    np.testing.assert_allclose(np.asarray(act_loaded), np.asarray(expected_act), atol=1e-5)

    # Resuming with mismatched scale_enemy_slot_features=False must fail fast.
    with pytest.raises(ValueError, match="scale_enemy_slot_features"):
        load_core_checkpoint(ckpt_dir, ts, expected_config=CoreTrainConfig(scale_enemy_slot_features=False))


def test_weapon_keep_init_bias_override_and_validation() -> None:
    """weapon_keep_init_bias overrides weapon_slot keep logit without touching other action init biases."""
    w0 = FLAT_WEAPON_SLOT_SLICE[0]
    base = default_flat_action_init_bias(FLAT_ACTION_DIM)
    assert base[w0] == pytest.approx(2.0)
    assert base[w0 + 1] == pytest.approx(-0.5)
    assert base[w0 + 2] == pytest.approx(-2.5)
    assert base[w0 + 3] == pytest.approx(-2.5)

    overridden = default_flat_action_init_bias(FLAT_ACTION_DIM, weapon_keep_init_bias=3.75)
    assert overridden[w0] == pytest.approx(3.75)
    for idx in range(FLAT_ACTION_DIM):
        if idx != w0:
            assert overridden[idx] == pytest.approx(base[idx])

    _, params = _dummy_ac_and_params(action_init_bias=overridden)
    assert float(params.pi_b[w0]) == pytest.approx(3.75)
    assert float(params.pi_b[w0 + 2]) == pytest.approx(-2.5)

    with pytest.raises(ValueError, match="weapon_keep_init_bias must be finite"):
        default_flat_action_init_bias(FLAT_ACTION_DIM, weapon_keep_init_bias=math.nan)
    with pytest.raises(ValueError, match="weapon_keep_init_bias must be finite"):
        CoreTrainConfig(weapon_keep_init_bias=math.inf)


def test_exam_weapon_and_fire_aim_diagnostics_accumulators_and_scores() -> None:
    """Verify pistol/knife tick fracs, fire aim errors, aggregation, and _format_exam_entry emission."""
    # 1. Backward-compatible defaults on CoreExamMetrics.
    default_m = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.1,
        kills_per_episode=1.0,
        deaths_per_episode=1.0,
        lives_ratio=1.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=4,
    )
    assert default_m.pistol_tick_frac == 0.0
    assert default_m.knife_tick_frac == 0.0
    assert default_m.fire_aim_yaw_error_deg == 0.0
    assert default_m.fire_aim_pitch_error_deg == 0.0

    # 2. Direct tick helper verification on a synthetic SimState.
    caps = BucketCaps(areas=2, edges=2, agents=2, rays=4)
    state = init_empty_state(jax.random.PRNGKey(0), 2, caps)
    # Lane 0: agent 0 (security) at origin yaw=10 deg, pitch=0 deg, holding pistol; sees agent 1 at (200, 0, 0).
    # Lane 1: agent 0 (security) at origin yaw=30 deg, pitch=0 deg, holding knife; sees agent 1 at (200, 0, 0).
    pos = jnp.zeros((2, 2, 3), dtype=jnp.float32).at[:, 1, 0].set(200.0)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT], [TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8)
    alive = jnp.ones((2, 2), dtype=jnp.bool_)
    active = jnp.ones((2, 2), dtype=jnp.bool_)
    stance = jnp.full((2, 2), STANCE_STAND, dtype=jnp.int8)
    yaw = jnp.asarray([[10.0, 180.0], [30.0, 180.0]], dtype=jnp.float32)
    pitch = jnp.zeros((2, 2), dtype=jnp.float32)
    slot = jnp.asarray(
        [[WEAPON_SLOT_SECONDARY, WEAPON_SLOT_PRIMARY], [WEAPON_SLOT_KNIFE, WEAPON_SLOT_PRIMARY]],
        dtype=jnp.int8,
    )
    sight = jnp.asarray(
        [[[False, True], [True, False]], [[False, True], [True, False]]],
        dtype=jnp.bool_,
    )
    state = state._replace(
        agents=state.agents._replace(
            pos=pos,
            team=team,
            alive=alive,
            active_mask=active,
            stance=stance,
            yaw=yaw,
            pitch=pitch,
            weapon=state.agents.weapon._replace(slot=slot),
        ),
        perception=state.perception._replace(sight_matrix=sight),
    )
    alive_ctrl = jnp.asarray([[True, False], [True, False]], dtype=jnp.bool_)
    pistol_t, knife_t = _tick_weapon_slot_counts(state, alive_ctrl=alive_ctrl)
    np.testing.assert_allclose(np.asarray(pistol_t), [1.0, 0.0])
    np.testing.assert_allclose(np.asarray(knife_t), [0.0, 1.0])

    # Only lane 0 orders fire; lane 1 does not fire (so lane 1's 30 deg yaw error is excluded from fire_aim_*).
    action = idle_sim_action(2, 2)
    fire_arr = jnp.asarray([[True, False], [False, False]], dtype=jnp.bool_)
    action = action._replace(combat=action.combat._replace(fire=fire_arr))
    out_diag = _tick_aim_and_reload_diagnostics(
        state,
        state,
        action,
        jnp.zeros((2, 2), dtype=jnp.int32),
        active_ctrl=alive_ctrl,
        alive_ctrl=alive_ctrl,
        min_visible_ticks=10,  # high streak gate so general aim_vis=0, while fire_aim still records!
    )
    tick_fire_aim_yaw, tick_fire_aim_pitch, tick_fire_aim_ticks = out_diag[8], out_diag[9], out_diag[10]
    np.testing.assert_allclose(np.asarray(tick_fire_aim_ticks), [1.0, 0.0])
    np.testing.assert_allclose(np.asarray(tick_fire_aim_yaw), [10.0, 0.0], atol=1e-3)
    assert float(tick_fire_aim_pitch[0]) > 0.0  # eye_z != chest_z at 200u
    assert float(tick_fire_aim_pitch[1]) == 0.0


def test_exam_weapon_and_fire_aim_metrics_aggregation_and_scores() -> None:
    """Verify _metrics_from_batch_out, _aggregate_exam_metrics, and _format_exam_entry for new diagnostics."""
    default_m = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.1,
        kills_per_episode=1.0,
        deaths_per_episode=1.0,
        lives_ratio=1.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=4,
    )
    z2 = jnp.zeros((2,), dtype=jnp.float32)
    batch = _ExamBatchOut(
        won=jnp.asarray([1.0, 0.0], dtype=jnp.float32),
        total_reward=jnp.asarray([1.0, -1.0], dtype=jnp.float32),
        kills=jnp.asarray([1.0, 0.0], dtype=jnp.float32),
        team_kills=z2,
        deaths=jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        objectives=z2,
        damage_dealt=jnp.asarray([100.0, 20.0], dtype=jnp.float32),
        extreme_pitch_ticks=z2,
        alive_ticks=jnp.asarray([10.0, 10.0], dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=z2,
        no_vis_alive_ticks=z2,
        aim_yaw_error_sum=z2,
        aim_pitch_error_sum=z2,
        aim_visible_ticks=z2,
        empty_mag_reload_ticks=z2,
        empty_mag_ticks=z2,
        pistol_ticks=jnp.asarray([3.0, 1.0], dtype=jnp.float32),
        knife_ticks=jnp.asarray([0.0, 2.0], dtype=jnp.float32),
        fire_aim_yaw_error_sum=jnp.asarray([12.0, 18.0], dtype=jnp.float32),
        fire_aim_pitch_error_sum=jnp.asarray([4.0, 8.0], dtype=jnp.float32),
        fire_aim_ticks=jnp.asarray([2.0, 1.0], dtype=jnp.float32),
    )
    m = _metrics_from_batch_out(batch, episodes=2)
    assert m.pistol_tick_frac == pytest.approx(4.0 / 20.0)
    assert m.knife_tick_frac == pytest.approx(2.0 / 20.0)
    assert m.fire_aim_yaw_error_deg == pytest.approx(30.0 / 3.0)
    assert m.fire_aim_pitch_error_deg == pytest.approx(12.0 / 3.0)

    agg = _aggregate_exam_metrics([m, default_m])
    assert agg.pistol_tick_frac == pytest.approx((0.2 * 2 + 0.0 * 4) / 6.0)
    assert agg.knife_tick_frac == pytest.approx((0.1 * 2 + 0.0 * 4) / 6.0)
    assert agg.fire_aim_yaw_error_deg == pytest.approx((10.0 * 2 + 0.0 * 4) / 6.0)
    assert agg.fire_aim_pitch_error_deg == pytest.approx((4.0 * 2 + 0.0 * 4) / 6.0)

    # 4. _format_exam_entry emits all 4 new scores.
    train_dir = Path(__file__).resolve().parents[2] / "scripts" / "train"
    if str(train_dir) not in sys.path:
        sys.path.insert(0, str(train_dir))
    spec = importlib.util.spec_from_file_location("_common_mod_test", train_dir / "_common.py")
    assert spec is not None
    assert spec.loader is not None
    common_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = common_mod
    spec.loader.exec_module(common_mod)

    baselines = common_mod.BaselineMetricsBundle(scripted=default_m, random=default_m, idle=default_m)
    entry = common_mod._format_exam_entry(
        checkpoint_name="step_000100",
        stage="level0-combat-1v1",
        step=100,
        policy_m=m,
        baselines=baselines,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=10),
    )
    assert entry["scores"]["pistol_tick_frac"] == pytest.approx(m.pistol_tick_frac)
    assert entry["scores"]["knife_tick_frac"] == pytest.approx(m.knife_tick_frac)
    assert entry["scores"]["fire_aim_yaw_error_deg"] == pytest.approx(m.fire_aim_yaw_error_deg)
    assert entry["scores"]["fire_aim_pitch_error_deg"] == pytest.approx(m.fire_aim_pitch_error_deg)


def test_train_l0_cli_parses_new_flags() -> None:
    """train_l0.py exposes --scale-enemy-slot-features and --weapon-keep-init-bias with safe defaults."""
    train_dir = Path(__file__).resolve().parents[2] / "scripts" / "train"
    if str(train_dir) not in sys.path:
        sys.path.insert(0, str(train_dir))
    spec = importlib.util.spec_from_file_location("_train_l0_mod_test", train_dir / "train_l0.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    parser = mod.build_parser()
    defaults = parser.parse_args(["--maps-dir", "/tmp/m", "--out-dir", "/tmp/o"])
    assert defaults.scale_enemy_slot_features is False
    assert defaults.weapon_keep_init_bias is None

    parsed = parser.parse_args(
        ["--maps-dir", "/tmp/m", "--out-dir", "/tmp/o", "--scale-enemy-slot-features", "--weapon-keep-init-bias", "3.5"]
    )
    assert parsed.scale_enemy_slot_features is True
    assert parsed.weapon_keep_init_bias == pytest.approx(3.5)
