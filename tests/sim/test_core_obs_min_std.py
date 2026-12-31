"""Tests for per-channel observation normalization std floor (`obs_min_std`) and constant-input protection."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build.core_players import CorePlayers
from mapgen.build.core_policy import load_core_model
from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.checkpoint import META_NAME, LoadedCorePolicy, load_core_policy, save_core_checkpoint
from mapgen.sim.core.exams_eval import _eval_policy_step, _extract_policy_meta
from mapgen.sim.core.exams_l0 import make_l0_combat_env_from_map_spec
from mapgen.sim.core.hierarchy import (
    L1_DIRECTIVE_DIM,
    eval_frozen_policy_per_agent,
    eval_frozen_policy_single,
)
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.state import BucketCaps
from mapgen.sim.core.step import (
    BASE_OBS_DIM,
    ENEMY_OBS_DIM,
    L0_CONSTANT_FLAG_OBS_INDICES,
    OBS_FLAG_MIN_STD,
    OBS_LAYOUT_VERSION,
    OBS_RAY_CROUCH_MIN_STD,
    TACTICAL_OBS_DIM,
    TEAMMATE_OBS_DIM,
    WEAPON_OBS_DIM,
    default_core_obs_min_std,
    l0_obs_dim,
    obs_dim,
)
from mapgen.sim.core.train_runner import (
    CoreLevel,
    CoreTrainConfig,
    _build_checkpoint_extra_meta,
    default_training_map_spec,
    train_level0_core,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.policy import BodyState, Observation
from mapgen.sim.rl_norm import (
    ObsMinStd,
    RunningStats,
    init_running_stats,
    normalize_obs,
    obs_min_std_from_meta,
    update_running_stats,
)
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, TrainerConfig, init_train_state
from tests.sim.test_core_players import _corridor_simmap


def _make_zero_var_policy(
    tmp_path: Path,
    *,
    name: str,
    level: CoreLevel,
    obs_width: int,
    num_rays: int = 8,
    obs_min_std: ObsMinStd | None = None,
    legacy: bool = False,
    probe_channel: int = 30,
) -> tuple[Path, LoadedCorePolicy]:
    """Create a policy whose first encoder layer reads only `probe_channel` with zero running variance."""
    env = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_width,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=1,
        num_agents=1,
        max_episode_steps=4,
    )

    def _reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
        del key, params
        return jnp.zeros((1,), dtype=jnp.float32), jnp.zeros((1, obs_width), dtype=jnp.float32)

    effective_min_std: ObsMinStd = (
        0.0
        if legacy
        else (default_core_obs_min_std(obs_width, num_rays=num_rays) if obs_min_std is None else obs_min_std)
    )
    rl_cfg = TrainerConfig(hidden_dim=8, obs_min_std=effective_min_std)
    state = init_train_state(jax.random.PRNGKey(31), env, _reset, None, rl_cfg)
    w1 = jnp.zeros_like(state.params.enc_w1).at[probe_channel, :].set(0.15)
    var = jnp.ones((obs_width,), dtype=jnp.float32).at[probe_channel].set(0.0)
    state = state._replace(
        params=state.params._replace(enc_w1=w1),
        obs_stats=RunningStats(
            mean=jnp.zeros((obs_width,), dtype=jnp.float32),
            var=var,
            count=jnp.asarray(100.0, dtype=jnp.float32),
        ),
    )
    extra_meta: dict[str, Any] = {"obs_layout_version": OBS_LAYOUT_VERSION}
    if not legacy:
        extra_meta["obs_min_std"] = (
            list(effective_min_std) if isinstance(effective_min_std, tuple) else float(effective_min_std)
        )

    ckpt_dir = tmp_path / name
    save_core_checkpoint(
        ckpt_dir,
        state,
        level=level,
        obs_dim=obs_width,
        action_dim=FLAT_ACTION_DIM,
        config=CoreTrainConfig(
            num_rays=num_rays,
            hidden_dim=8,
            action_dist="tanh_gaussian",
            obs_min_std=effective_min_std,
        ),
        step=1,
        prng_key=jax.random.PRNGKey(32),
        extra_meta=extra_meta,
    )
    if legacy:
        # Simulate a legacy checkpoint saved before `obs_min_std` existed in meta.json.
        meta_path = ckpt_dir / META_NAME
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.get("extra_meta", {}).pop("obs_min_std", None)
        meta.get("config", {}).pop("obs_min_std", None)
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return ckpt_dir, load_core_policy(ckpt_dir)


def test_default_core_obs_min_std_layout_and_sharp_aiming_channels() -> None:
    """Default per-channel floor protects sparse flags, teammates, and ray-crouch while keeping aiming at 0.0."""
    num_rays = 32
    width = obs_dim(BucketCaps(rays=num_rays))
    assert width == 319
    floor = default_core_obs_min_std(width, num_rays=num_rays)
    assert len(floor) == width

    # Sparse binary flags: on_ladder (11), blind (31), deaf (32) -> 1.0
    assert L0_CONSTANT_FLAG_OBS_INDICES == (11, 31, 32)
    for idx in L0_CONSTANT_FLAG_OBS_INDICES:
        assert floor[idx] == OBS_FLAG_MIN_STD == 1.0

    # Teammate block (269..288) + reserved enemy_light_spot (289..298) -> 1.0
    teammate_start = BASE_OBS_DIM + num_rays * 3 + TACTICAL_OBS_DIM + WEAPON_OBS_DIM
    assert teammate_start == 269
    assert teammate_start + TEAMMATE_OBS_DIM == 289
    for idx in range(teammate_start, teammate_start + TEAMMATE_OBS_DIM):
        assert floor[idx] == OBS_FLAG_MIN_STD == 1.0

    # Ray crouch (3rd channel of every ray: 47, 50, ..., 140) -> 0.25; stand & hit stay 0.0
    for ray_i in range(num_rays):
        base = BASE_OBS_DIM + ray_i * 3
        assert floor[base] == 0.0
        assert floor[base + 1] == 0.0
        assert floor[base + 2] == OBS_RAY_CROUCH_MIN_STD == 0.25

    # Aiming channels (vis_enemies_count=33, visible enemy block=141..147: dir_fwd/right/up, dist, yaw_err, pitch_err)
    enemy_start = BASE_OBS_DIM + num_rays * 3
    assert floor[33] == 0.0
    for idx in range(enemy_start, enemy_start + ENEMY_OBS_DIM):
        assert floor[idx] == 0.0

    # Trailing directive suffix channels stay 0.0.
    floor_with_dir = default_core_obs_min_std(width + L1_DIRECTIVE_DIM, num_rays=num_rays)
    assert floor_with_dir[:width] == floor
    assert all(v == 0.0 for v in floor_with_dir[width:])


def test_normalize_obs_supports_scalar_and_per_channel_min_std() -> None:
    """`normalize_obs` supports scalar, per-channel sequence/array, and short-vector zero padding."""
    stats = RunningStats(
        mean=jnp.asarray([0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        # ch0: sparse flag (var=0), ch1: ray crouch (var=0), ch2: tight aim (std=0.03), ch3: suffix (var=0.04)
        var=jnp.asarray([0.0, 0.0, 0.03**2, 0.04], dtype=jnp.float32),
        count=jnp.asarray(100.0, dtype=jnp.float32),
    )
    obs = jnp.asarray([[1.0, 1.0, 0.06, 0.4]], dtype=jnp.float32)

    default_norm = normalize_obs(obs, stats)
    zero_floor_norm = normalize_obs(obs, stats, min_std=0.0)
    np.testing.assert_array_equal(np.asarray(default_norm), np.asarray(zero_floor_norm))
    assert float(default_norm[0, 0]) == 10.0
    assert float(default_norm[0, 1]) == 10.0

    # Per-channel vector shorter than obs_dim pads trailing dims with 0.0.
    vec_norm = normalize_obs(obs, stats, min_std=(1.0, 0.25, 0.0))
    np.testing.assert_allclose(float(vec_norm[0, 0]), 1.0, atol=1e-6)
    np.testing.assert_allclose(float(vec_norm[0, 1]), 4.0, atol=1e-6)
    # Tight aim channel (min_std=0.0) is bit-for-bit identical to unfloored normalization (~2.0, not weakened).
    np.testing.assert_array_equal(np.asarray(vec_norm[:, 2]), np.asarray(default_norm[:, 2]))
    np.testing.assert_array_equal(np.asarray(vec_norm[:, 3]), np.asarray(default_norm[:, 3]))

    # JAX array min_std matches tuple min_std identically.
    arr_norm = normalize_obs(obs, stats, min_std=jnp.asarray([1.0, 0.25, 0.0, 0.0], dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(vec_norm), np.asarray(arr_norm))


def test_obs_min_std_from_meta_and_config_validation() -> None:
    """`obs_min_std_from_meta` handles scalar, list, and legacy None/missing, and configs validate bounds."""
    assert obs_min_std_from_meta(None) == 0.0
    assert obs_min_std_from_meta({}) == 0.0
    assert obs_min_std_from_meta({"extra_meta": {}, "config": {}}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": True}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": -0.5}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": float("nan")}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": 0.2}) == 0.2
    assert obs_min_std_from_meta({"extra_meta": {"obs_min_std": [0.0, 1.0, 0.25]}}) == (0.0, 1.0, 0.25)
    assert obs_min_std_from_meta({"extra_meta": {"obs_min_std": []}}) == 0.0
    assert obs_min_std_from_meta({"config": {"obs_min_std": 0.1}}) == 0.1
    assert obs_min_std_from_meta({"extra_meta": {"obs_min_std": 0.0}, "config": {"obs_min_std": [1.0, 1.0]}}) == 0.0

    cfg = CoreTrainConfig()
    assert cfg.obs_min_std is None
    rl_cfg = cfg.to_rl_trainer_config()
    assert rl_cfg.obs_min_std == default_core_obs_min_std(obs_dim(BucketCaps(rays=cfg.num_rays)), num_rays=cfg.num_rays)
    assert TrainerConfig().obs_min_std == 0.0

    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    expected_vec = list(default_core_obs_min_std(l0_obs_dim(spec.config.caps), num_rays=int(spec.config.caps.rays)))
    extra_default = _build_checkpoint_extra_meta([spec], stride=1, max_ticks=300, level="level0")
    extra_custom = _build_checkpoint_extra_meta(
        [spec], stride=1, max_ticks=300, level="level0", cfg=CoreTrainConfig(obs_min_std=0.25)
    )
    assert extra_default["obs_min_std"] == expected_vec
    assert extra_custom["obs_min_std"] == 0.25

    for bad in (-0.01, float("nan"), float("inf"), (0.0, -0.1), (0.0, float("nan"))):
        with pytest.raises(ValueError, match="obs_min_std"):
            CoreTrainConfig(obs_min_std=bad)
        with pytest.raises(ValueError, match="obs_min_std"):
            TrainerConfig(obs_min_std=bad)


def test_l0_combat_rollout_constant_channels_are_masked_or_bounded_by_obs_min_std() -> None:
    """In an L0 combat rollout, flags, teammates, and ray-crouch are bounded under 0->1 while aiming stays 0.0."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    num_rays = int(spec.config.caps.rays)
    batch_size = 8
    steps = 16
    env_spec, reset_fn, step_fn = make_l0_combat_env_from_map_spec(spec, batch_size=batch_size, max_ticks=64)
    assert isinstance(env_spec.obs_spec, ArraySpec)
    width = env_spec.obs_spec.shape[0]

    key = jax.random.PRNGKey(41)
    k_reset, key = jax.random.split(key)
    env_state, obs = reset_fn(k_reset, spec.tables)
    stats = update_running_stats(init_running_stats((width,)), obs)
    for _ in range(steps):
        k_act, k_step, key = jax.random.split(key, 3)
        act = jax.random.uniform(k_act, (batch_size, FLAT_ACTION_DIM), minval=-1.0, maxval=1.0, dtype=jnp.float32)
        env_state, step_out = step_fn(k_step, env_state, act, spec.tables)
        stats = update_running_stats(stats, step_out.obs)

    std_np = np.asarray(jnp.sqrt(jnp.maximum(stats.var, 0.0)))
    floor = default_core_obs_min_std(width, num_rays=num_rays)
    ray_crouch_indices = [BASE_OBS_DIM + r * 3 + 2 for r in range(num_rays)]
    teammate_start = BASE_OBS_DIM + num_rays * 3 + TACTICAL_OBS_DIM + WEAPON_OBS_DIM
    flag_and_teammate_indices = [
        *L0_CONSTANT_FLAG_OBS_INDICES,
        *range(teammate_start, teammate_start + TEAMMATE_OBS_DIM),
    ]

    # L0 combat env emits compact L0 obs (physically excluding macro channels).
    assert width == l0_obs_dim(spec.config.caps)

    # Perturb every channel by its real full-scale range (+1.0 above running mean).
    perturbed = stats.mean[None, :] + jnp.float32(1.0)
    normed_protected = np.asarray(normalize_obs(perturbed, stats, clip=10.0, min_std=floor))[0]
    normed_unprotected = np.asarray(normalize_obs(perturbed, stats, clip=10.0, min_std=0.0))[0]

    for ch in flag_and_teammate_indices:
        assert abs(float(normed_protected[ch])) <= 1.0 + 1e-5
        assert abs(float(normed_protected[ch])) <= 5.0
        if float(std_np[ch]) == 0.0:
            assert float(normed_unprotected[ch]) == 10.0

    for ch in ray_crouch_indices:
        assert abs(float(normed_protected[ch])) <= 4.0 + 1e-5
        assert abs(float(normed_protected[ch])) <= 5.0
        if float(std_np[ch]) == 0.0:
            assert float(normed_unprotected[ch]) == 10.0

    # Aiming channels (vis_enemies_count_norm=33, enemy dir/dist/yaw_err/pitch_err) remain unfloored (0.0).
    enemy_start = BASE_OBS_DIM + num_rays * 3
    assert floor[33] == 0.0
    for ch in range(enemy_start, enemy_start + ENEMY_OBS_DIM):
        assert floor[ch] == 0.0


def test_obs_min_std_consistent_across_training_and_all_inference_paths(tmp_path: Path) -> None:
    """Checkpoint, hierarchy, and exams all apply per-channel `obs_min_std` and keep legacy checkpoints exact."""
    sim_map = replace(_corridor_simmap(), doors=())
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=8)
    base_dim = obs_dim(spec.config.caps)
    num_rays = spec.config.caps.rays
    probe_channel = 31  # blind flag (protected by 1.0 floor in default_core_obs_min_std)
    expected_floor = default_core_obs_min_std(base_dim, num_rays=num_rays)

    _, new_pol = _make_zero_var_policy(
        tmp_path,
        name="ckpt_min_std",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        obs_min_std=expected_floor,
        probe_channel=probe_channel,
    )
    _, legacy_pol = _make_zero_var_policy(
        tmp_path,
        name="ckpt_legacy",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        legacy=True,
        probe_channel=probe_channel,
    )

    assert obs_min_std_from_meta(new_pol.meta) == expected_floor
    assert obs_min_std_from_meta(legacy_pol.meta) == 0.0

    batch_size = 2
    num_agents = spec.config.caps.agents
    obs = jnp.zeros((batch_size, base_dim), dtype=jnp.float32).at[:, probe_channel].set(1.0)
    obs_all = jnp.broadcast_to(obs[:, None, :], (batch_size, num_agents, base_dim))
    h0 = jnp.zeros((batch_size, 8), dtype=jnp.float32)
    h_all = jnp.zeros((batch_size, num_agents, 8), dtype=jnp.float32)
    done0 = jnp.zeros((batch_size,), dtype=jnp.bool_)

    env_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(base_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=4,
    )
    for pol, expected_min_std in ((new_pol, expected_floor), (legacy_pol, 0.0)):
        model = RecurrentActorCritic.from_spec(env_spec, TrainerConfig(hidden_dim=8, obs_min_std=expected_min_std))
        ref_normed = model._norm_obs(obs, pol.obs_norm)
        ref_h, ref_feat = model.gru_step(pol.params.gru, h0, model.encode(pol.params, ref_normed), done0)
        ref_act = jnp.tanh((ref_feat @ pol.params.pi_w + pol.params.pi_b).astype(jnp.float32))

        act_ckpt, h_ckpt, _ = pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
        np.testing.assert_allclose(np.asarray(act_ckpt), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_ckpt), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

        act_hier, h_hier = eval_frozen_policy_single(pol, obs, h0, done0)
        np.testing.assert_allclose(np.asarray(act_hier), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_hier), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

        act_pa, h_pa = eval_frozen_policy_per_agent(pol, obs_all, h_all, done0)
        np.testing.assert_allclose(np.asarray(act_pa[:, 0, :]), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_pa[:, 0, :]), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

        p_meta = _extract_policy_meta(pol)
        assert p_meta.obs_min_std == expected_min_std
        act_exam, h_exam = _eval_policy_step(pol.params, pol.obs_norm, obs, h0, done_b=done0, p_meta=p_meta)
        np.testing.assert_allclose(np.asarray(act_exam), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_exam), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

    new_act, _, _ = new_pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
    legacy_act, _, _ = legacy_pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
    assert float(jnp.max(jnp.abs(new_act - legacy_act))) > 1e-4


def test_live_core_players_respects_obs_min_std_and_legacy_default(tmp_path: Path) -> None:
    """`load_core_model` and `CorePlayers.decide` honor per-channel `obs_min_std` and legacy 0.0 default."""
    sim_map = replace(_corridor_simmap(), doors=())
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=8)
    base_dim = l0_obs_dim(spec.config.caps)
    num_rays = spec.config.caps.rays
    probe_channel = 31  # blind flag -> 1.0 floor in default_core_obs_min_std
    expected_floor = default_core_obs_min_std(base_dim, num_rays=num_rays)

    new_dir, _ = _make_zero_var_policy(
        tmp_path,
        name="live_min_std",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        obs_min_std=expected_floor,
        probe_channel=probe_channel,
    )
    legacy_dir, _ = _make_zero_var_policy(
        tmp_path,
        name="live_legacy",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        legacy=True,
        probe_channel=probe_channel,
    )

    new_model = load_core_model(new_dir)
    legacy_model = load_core_model(legacy_dir)
    assert new_model.obs_min_std == expected_floor
    assert legacy_model.obs_min_std == 0.0

    live_obs = Observation(
        time=1.0,
        player=1,
        position=(200.0, 80.0, 0.0),
        health=100,
        view=(0.0, 0.0),
        nav_area=0,
        body=BodyState(blind=1.0),
    )
    batch_obs = [live_obs] * 32
    fresh = np.ones((32,), dtype=np.bool_)
    new_players = CorePlayers(new_model, sim_map)
    legacy_players = CorePlayers(legacy_model, sim_map)
    live_new_act, _ = new_players.decide(batch_obs, new_players.no_memory(), fresh)
    live_legacy_act, _ = legacy_players.decide(batch_obs, legacy_players.no_memory(), fresh)
    assert float(np.max(jnp.abs(live_new_act - live_legacy_act))) > 1e-4


def test_resume_from_legacy_checkpoint_preserves_zero_obs_min_std(tmp_path: Path) -> None:
    """Resuming a legacy checkpoint without `obs_min_std` keeps `0.0` instead of shifting normalization."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    run1_dir = tmp_path / "run_legacy"
    train_level0_core(
        spec,
        run1_dir,
        CoreTrainConfig(
            iterations=1,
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
    latest1 = run1_dir / "checkpoints" / "latest"
    meta_path = latest1 / META_NAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Confirm fresh training wrote the per-channel list of length l0_obs_dim.
    expected_vec = list(default_core_obs_min_std(l0_obs_dim(spec.config.caps), num_rays=int(spec.config.caps.rays)))
    assert meta["extra_meta"]["obs_min_std"] == expected_vec

    # Strip `obs_min_std` to simulate a legacy checkpoint, then resume into a new run dir.
    meta["extra_meta"].pop("obs_min_std", None)
    meta["config"].pop("obs_min_std", None)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    run2_dir = tmp_path / "run_resumed"
    train_level0_core(
        spec,
        run2_dir,
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=8,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            checkpoint_every=1,
            resume_from=latest1,
        ),
    )
    resumed_meta = json.loads((run2_dir / "checkpoints" / "latest" / META_NAME).read_text(encoding="utf-8"))
    assert obs_min_std_from_meta(resumed_meta) == 0.0
    assert resumed_meta["extra_meta"]["obs_min_std"] == 0.0
