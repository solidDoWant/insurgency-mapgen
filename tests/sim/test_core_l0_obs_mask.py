"""Tests for zero-masking macro/objective/meta observation channels on Level-0 only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.core_players import CorePlayers
from mapgen.build.core_policy import input_vectors, load_core_model
from mapgen.sim.core.adapters import (
    COMMANDER_GLOBAL_DIM,
    FLAT_ACTION_DIM,
    make_level0_env_from_map_spec,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy, save_core_checkpoint
from mapgen.sim.core.exams_eval import _eval_policy_step, _extract_policy_meta
from mapgen.sim.core.exams_l0 import make_l0_combat_env_from_map_spec
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    eval_frozen_policy_per_agent,
    eval_frozen_policy_single,
    l0_directive_obs_dim,
    make_level2_commander_env_from_map_spec,
)
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY, init_gear_state
from mapgen.sim.core.step import (
    L0_MACRO_OBS_INDICES,
    OBS_LAYOUT_VERSION,
    build_obs,
    mask_l0_macro_obs,
    mask_obs_indices,
    obs_dim,
    obs_zero_mask_from_meta,
    sim_reset,
)
from mapgen.sim.core.train_runner import (
    CoreLevel,
    CoreTrainConfig,
    _build_checkpoint_extra_meta,
    default_training_map_spec,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.policy import BodyState, ObjectiveState, Observation
from mapgen.sim.rl_trainer_core import TrainerConfig, init_train_state
from tests.sim.test_core_players import _corridor_simmap


def _make_dummy_policy(
    tmp_path: Path,
    *,
    name: str,
    level: CoreLevel,
    obs_width: int,
    action_width: int = FLAT_ACTION_DIM,
    num_rays: int = 8,
    macro_only_weights: bool = False,
    obs_zero_mask: tuple[int, ...] | None = None,
) -> tuple[Path, LoadedCorePolicy]:
    env = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_width,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_width,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=1,
        num_agents=1,
        max_episode_steps=4,
    )

    def _reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
        del key, params
        return jnp.zeros((1,), dtype=jnp.float32), jnp.zeros((1, obs_width), dtype=jnp.float32)

    state = init_train_state(jax.random.PRNGKey(11), env, _reset, None, TrainerConfig(hidden_dim=8))
    if macro_only_weights:
        w1 = jnp.zeros_like(state.params.enc_w1).at[jnp.asarray(L0_MACRO_OBS_INDICES, dtype=jnp.int32), :].set(0.2)
        state = state._replace(
            params=state.params._replace(enc_w1=w1),
            obs_stats=state.obs_stats._replace(
                mean=jnp.zeros((obs_width,), dtype=jnp.float32),
                var=jnp.ones((obs_width,), dtype=jnp.float32),
            ),
        )
    extra_meta: dict[str, Any] = {"obs_layout_version": OBS_LAYOUT_VERSION}
    if obs_zero_mask is not None:
        extra_meta["obs_zero_mask"] = list(obs_zero_mask)
    ckpt_dir = tmp_path / name
    save_core_checkpoint(
        ckpt_dir,
        state,
        level=level,
        obs_dim=obs_width,
        action_dim=action_width,
        config=CoreTrainConfig(num_rays=num_rays, hidden_dim=8),
        step=1,
        prng_key=jax.random.PRNGKey(12),
        extra_meta=extra_meta,
    )
    return ckpt_dir, load_core_policy(ckpt_dir)


def test_mask_l0_macro_obs_zeros_exact_channels_and_preserves_combat_light_and_directive_features() -> None:
    """Every macro/objective/meta index is zeroed while combat, light, and directive channels stay intact."""
    assert L0_MACRO_OBS_INDICES == (13, 36, 37, 38, 39, 40, 41, 42, 43, 44)
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    batch_size = 2
    state, _ = sim_reset(jax.random.PRNGKey(1), spec.tables, spec.config, batch_size=batch_size, rules=spec.rules)

    # Put both lanes into rich non-zero macro/objective states:
    # lane 0: non-counterattack capture zone contested with round_time_rem=0.25, Insurgent team, light_on=True
    # lane 1: stage 3 cache + counterattack active with ctr_time_rem > 0, Security team, light_on=True
    zones = spec.tables.objective_zones
    assert zones is not None
    custom_zones = jnp.broadcast_to(zones[None, :, :], (batch_size, zones.shape[0], zones.shape[1])).copy()
    agent0_pos = state.agents.pos[:, 0, :]
    custom_zones = custom_zones.at[0, 0, :3].set(agent0_pos[0]).at[0, 0, 3].set(10000.0).at[0, 0, 4].set(0.0)
    last_stage = int(custom_zones.shape[1]) - 1
    custom_zones = (
        custom_zones.at[1, last_stage, :3]
        .set(agent0_pos[1])
        .at[1, last_stage, 3]
        .set(10000.0)
        .at[1, last_stage, 4]
        .set(1.0)
    )
    tables = spec.tables._replace(objective_zones=custom_zones)

    agents = state.agents._replace(
        team=state.agents.team.at[0, 0].set(TEAM_INSURGENT).at[1, 0].set(TEAM_SECURITY),
        vel=state.agents.vel.at[:, 0, 0].set(120.0),
    )
    gear = init_gear_state(batch_size, spec.config.caps, has_light=True)._replace(
        light_on=jnp.ones((batch_size, spec.config.caps.agents), dtype=jnp.bool_)
    )
    objectives = state.objectives._replace(
        stage=jnp.asarray([0, 3], dtype=jnp.int32),
        capture_progress=jnp.asarray([0.8, 0.5], dtype=jnp.float32),
        cache_health=jnp.asarray([100.0, 75.0], dtype=jnp.float32),
        counterattack=jnp.asarray([False, True], dtype=jnp.bool_),
        counter_ticks=jnp.asarray([2250, 600], dtype=jnp.int32),
    )
    rich_state = state._replace(agents=agents, gear=gear, objectives=objectives)
    raw_obs = build_obs(rich_state, spec.config, max_ticks=9000, tables=tables)
    raw_np = np.asarray(raw_obs[:, 0, :])

    # Verify every single channel in L0_MACRO_OBS_INDICES is actually exercised (non-zero in at least one lane).
    for idx in L0_MACRO_OBS_INDICES:
        assert bool(np.any(raw_np[:, idx] != 0.0)), f"Expected raw obs index {idx} to be non-zero before masking"

    # Empty index list is a no-op.
    np.testing.assert_array_equal(np.asarray(mask_obs_indices(raw_obs, ())), np.asarray(raw_obs))

    # Mask works across 3D [B, A, D], 2D [B, D], 1D [D], and with appended directive suffix.
    masked_3d = mask_l0_macro_obs(raw_obs)
    masked_2d = mask_l0_macro_obs(raw_obs[:, 0, :])
    masked_1d = mask_l0_macro_obs(raw_obs[0, 0, :])
    assert masked_3d.shape == raw_obs.shape
    assert masked_2d.shape == raw_obs[:, 0, :].shape
    assert masked_1d.shape == raw_obs[0, 0, :].shape

    masked_idx_set = set(L0_MACRO_OBS_INDICES)
    keep_indices = [i for i in range(raw_obs.shape[-1]) if i not in masked_idx_set]
    assert np.all(np.asarray(masked_3d)[..., list(L0_MACRO_OBS_INDICES)] == 0.0)
    assert np.all(np.asarray(masked_2d)[:, list(L0_MACRO_OBS_INDICES)] == 0.0)
    assert np.all(np.asarray(masked_1d)[list(L0_MACRO_OBS_INDICES)] == 0.0)
    np.testing.assert_array_equal(np.asarray(masked_3d)[..., keep_indices], np.asarray(raw_obs)[..., keep_indices])
    np.testing.assert_array_equal(np.asarray(masked_2d)[:, keep_indices], raw_np[:, keep_indices])
    np.testing.assert_array_equal(np.asarray(masked_1d)[keep_indices], raw_np[0, keep_indices])

    # has_light (28) and light_on (29) are preserved for L0.
    assert np.all(np.asarray(masked_2d)[:, 28] == 1.0)
    assert np.all(np.asarray(masked_2d)[:, 29] == 1.0)

    # Appended L1 directive suffix is completely untouched by masking.
    directive_suffix = jnp.linspace(-0.75, 0.75, L1_DIRECTIVE_DIM, dtype=jnp.float32)
    with_dir = jnp.concatenate(
        [raw_obs[:, 0, :], jnp.broadcast_to(directive_suffix, (batch_size, L1_DIRECTIVE_DIM))], axis=-1
    )
    masked_with_dir = mask_l0_macro_obs(with_dir)
    assert np.all(np.asarray(masked_with_dir)[:, list(L0_MACRO_OBS_INDICES)] == 0.0)
    np.testing.assert_array_equal(
        np.asarray(masked_with_dir)[:, -L1_DIRECTIVE_DIM:], np.asarray(with_dir)[:, -L1_DIRECTIVE_DIM:]
    )


def test_checkpoint_extra_meta_records_obs_zero_mask_for_l0_only() -> None:
    """_build_checkpoint_extra_meta writes obs_zero_mask for level0 and omits it for level1/level2."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    l0_extra = _build_checkpoint_extra_meta([spec], stride=1, max_ticks=300, level="level0")
    l1_extra = _build_checkpoint_extra_meta([spec], stride=6, max_ticks=1800, level="level1")
    l2_extra = _build_checkpoint_extra_meta([spec], stride=10, max_ticks=1800, level="level2")

    assert l0_extra["obs_zero_mask"] == list(L0_MACRO_OBS_INDICES)
    assert "obs_zero_mask" not in l1_extra
    assert "obs_zero_mask" not in l2_extra
    assert obs_zero_mask_from_meta({"extra_meta": l0_extra}) == L0_MACRO_OBS_INDICES
    assert obs_zero_mask_from_meta({"extra_meta": l1_extra}) == ()
    assert obs_zero_mask_from_meta({}) == ()


def test_l0_envs_mask_macro_channels_while_l1_and_l2_keep_them() -> None:
    """L0 training/combat envs zero L0_MACRO_OBS_INDICES on reset and step; L1/L2 keep objective/round channels."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    batch_size = 8
    zero_act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    for include_dir in (False, True):
        env_spec, reset_fn, step_fn = make_level0_env_from_map_spec(
            spec,
            batch_size=batch_size,
            max_ticks=64,
            include_l1_directive=include_dir,
            randomize_round_clock=True,
        )
        expected_dim = l0_directive_obs_dim(spec.config.caps) if include_dir else obs_dim(spec.config.caps)
        assert isinstance(env_spec.obs_spec, ArraySpec)
        assert env_spec.obs_spec.shape == (expected_dim,)
        st0, obs0 = reset_fn(jax.random.PRNGKey(21), spec.tables)
        _, out1 = step_fn(jax.random.PRNGKey(22), st0, zero_act, spec.tables)
        assert np.all(np.asarray(obs0)[:, list(L0_MACRO_OBS_INDICES)] == 0.0)
        assert np.all(np.asarray(out1.obs)[:, list(L0_MACRO_OBS_INDICES)] == 0.0)
        # Unmasked combat/health/alive/active channels remain active.
        assert np.all(np.asarray(obs0)[:, 7] > 0.0)  # health
        assert np.all(np.asarray(obs0)[:, 8] == 1.0)  # alive

    # L0 combat duel env also masks all L0_MACRO_OBS_INDICES on reset and step.
    combat_spec, c_reset, c_step = make_l0_combat_env_from_map_spec(spec, batch_size=batch_size, max_ticks=64)
    assert isinstance(combat_spec.obs_spec, ArraySpec)
    assert combat_spec.obs_spec.shape == (obs_dim(spec.config.caps),)
    cst0, cobs0 = c_reset(jax.random.PRNGKey(23), spec.tables)
    _, cout1 = c_step(jax.random.PRNGKey(24), cst0, zero_act, spec.tables)
    assert np.all(np.asarray(cobs0)[:, list(L0_MACRO_OBS_INDICES)] == 0.0)
    assert np.all(np.asarray(cout1.obs)[:, list(L0_MACRO_OBS_INDICES)] == 0.0)

    # L1 (single-agent and full-team) and L2 (flat and commander) keep macro/objective/round channels unmasked.
    _, l1_reset, _ = make_level1_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=64, randomize_round_clock=True
    )
    _, l1_obs = l1_reset(jax.random.PRNGKey(25), spec.tables)
    assert bool(np.any(np.asarray(l1_obs)[:, 13] != 0.0))  # team_code
    assert bool(np.any(np.asarray(l1_obs)[:, 40] > 0.0))  # round_time_rem

    _, l1_team_reset, _ = make_level1_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=64, control_full_team=True, randomize_round_clock=True
    )
    _, l1_team_obs = l1_team_reset(jax.random.PRNGKey(26), spec.tables)
    assert bool(np.any(np.asarray(l1_team_obs)[:, 13] != 0.0))
    assert bool(np.any(np.asarray(l1_team_obs)[:, 40] > 0.0))

    _, l2_reset, _ = make_level2_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=64, randomize_round_clock=True
    )
    _, l2_obs = l2_reset(jax.random.PRNGKey(27), spec.tables)
    assert bool(np.any(np.asarray(l2_obs)[:, 13] != 0.0))
    assert bool(np.any(np.asarray(l2_obs)[:, 40] > 0.0))

    _, l2_cmd_reset, _ = make_level2_commander_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=64, randomize_round_clock=True
    )
    _, l2_cmd_obs = l2_cmd_reset(jax.random.PRNGKey(28), spec.tables)
    # Commander global tail retains non-zero objective/clock/side macro features.
    assert bool(np.any(np.asarray(l2_cmd_obs)[:, -COMMANDER_GLOBAL_DIM:] != 0.0))


def test_frozen_policy_eval_in_hierarchy_and_exams_masks_l0_with_obs_zero_mask_only(tmp_path: Path) -> None:
    """Hierarchy, exam, and checkpoint act_fn mask only when obs_zero_mask is present in checkpoint meta."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    base_dim = obs_dim(spec.config.caps)
    _, l0_masked_pol = _make_dummy_policy(
        tmp_path,
        name="l0_masked",
        level="level0",
        obs_width=base_dim,
        num_rays=8,
        macro_only_weights=True,
        obs_zero_mask=L0_MACRO_OBS_INDICES,
    )
    _, l0_legacy_pol = _make_dummy_policy(
        tmp_path,
        name="l0_legacy",
        level="level0",
        obs_width=base_dim,
        num_rays=8,
        macro_only_weights=True,
        obs_zero_mask=None,
    )
    _, l1_pol = _make_dummy_policy(
        tmp_path,
        name="l1_macro",
        level="level1",
        obs_width=base_dim,
        num_rays=8,
        macro_only_weights=True,
        obs_zero_mask=None,
    )

    batch_size = 2
    num_agents = spec.config.caps.agents
    base_obs = jnp.zeros((batch_size, base_dim), dtype=jnp.float32)
    ood_obs = base_obs.at[:, jnp.asarray(L0_MACRO_OBS_INDICES, dtype=jnp.int32)].set(100.0)
    h0 = jnp.zeros((batch_size, 8), dtype=jnp.float32)
    done0 = jnp.zeros((batch_size,), dtype=jnp.bool_)

    # checkpoint.act_fn, hierarchy.eval_frozen_policy_single, eval_frozen_policy_per_agent, and exams._eval_policy_step:
    # new L0 with obs_zero_mask ignores +100 macro spikes; legacy L0 (no obs_zero_mask) and L1 still react.
    act_m0, h_m0, _ = l0_masked_pol.act_fn(base_obs, h0, prev_done=done0)
    act_m1, h_m1, _ = l0_masked_pol.act_fn(ood_obs, h0, prev_done=done0)
    np.testing.assert_array_equal(np.asarray(act_m0), np.asarray(act_m1))
    np.testing.assert_array_equal(np.asarray(h_m0), np.asarray(h_m1))

    l0_a0, l0_h0 = eval_frozen_policy_single(l0_masked_pol, base_obs, h0, done0)
    l0_a1, l0_h1 = eval_frozen_policy_single(l0_masked_pol, ood_obs, h0, done0)
    np.testing.assert_array_equal(np.asarray(l0_a0), np.asarray(l0_a1))
    np.testing.assert_array_equal(np.asarray(l0_h0), np.asarray(l0_h1))

    obs_all_0 = jnp.zeros((batch_size, num_agents, base_dim), dtype=jnp.float32)
    obs_all_ood = obs_all_0.at[:, :, jnp.asarray(L0_MACRO_OBS_INDICES, dtype=jnp.int32)].set(100.0)
    h_all = jnp.zeros((batch_size, num_agents, 8), dtype=jnp.float32)
    pa_l0_0, _ = eval_frozen_policy_per_agent(l0_masked_pol, obs_all_0, h_all, done0)
    pa_l0_1, _ = eval_frozen_policy_per_agent(l0_masked_pol, obs_all_ood, h_all, done0)
    np.testing.assert_array_equal(np.asarray(pa_l0_0), np.asarray(pa_l0_1))

    l0_meta = _extract_policy_meta(l0_masked_pol)
    ex_l0_0, ex_l0_h0 = _eval_policy_step(
        l0_masked_pol.params, l0_masked_pol.obs_norm, base_obs, h0, done_b=done0, p_meta=l0_meta
    )
    ex_l0_1, ex_l0_h1 = _eval_policy_step(
        l0_masked_pol.params, l0_masked_pol.obs_norm, ood_obs, h0, done_b=done0, p_meta=l0_meta
    )
    np.testing.assert_array_equal(np.asarray(ex_l0_0), np.asarray(ex_l0_1))
    np.testing.assert_array_equal(np.asarray(ex_l0_h0), np.asarray(ex_l0_h1))

    for unmasked_pol in (l0_legacy_pol, l1_pol):
        a0, _, _ = unmasked_pol.act_fn(base_obs, h0, prev_done=done0)
        a1, _, _ = unmasked_pol.act_fn(ood_obs, h0, prev_done=done0)
        assert float(jnp.max(jnp.abs(a0 - a1))) > 1e-3

        s0, _ = eval_frozen_policy_single(unmasked_pol, base_obs, h0, done0)
        s1, _ = eval_frozen_policy_single(unmasked_pol, ood_obs, h0, done0)
        assert float(jnp.max(jnp.abs(s0 - s1))) > 1e-3

        pa0, _ = eval_frozen_policy_per_agent(unmasked_pol, obs_all_0, h_all, done0)
        pa1, _ = eval_frozen_policy_per_agent(unmasked_pol, obs_all_ood, h_all, done0)
        assert float(jnp.max(jnp.abs(pa0 - pa1))) > 1e-3

        u_meta = _extract_policy_meta(unmasked_pol)
        ex0, _ = _eval_policy_step(
            unmasked_pol.params, unmasked_pol.obs_norm, base_obs, h0, done_b=done0, p_meta=u_meta
        )
        ex1, _ = _eval_policy_step(unmasked_pol.params, unmasked_pol.obs_norm, ood_obs, h0, done_b=done0, p_meta=u_meta)
        assert float(jnp.max(jnp.abs(ex0 - ex1))) > 1e-3


def test_live_core_policy_and_players_respect_obs_zero_mask_meta(tmp_path: Path) -> None:
    """Live input_vectors and CorePlayers.act_lower mask iff obs_zero_mask is present in checkpoint meta."""
    sim_map = replace(_corridor_simmap(), doors=())
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=8)
    base_dim = obs_dim(spec.config.caps)
    num_rays = spec.config.caps.rays

    l0_masked_dir, _ = _make_dummy_policy(
        tmp_path,
        name="live_l0_masked",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        macro_only_weights=True,
        obs_zero_mask=L0_MACRO_OBS_INDICES,
    )
    l0_legacy_dir, _ = _make_dummy_policy(
        tmp_path,
        name="live_l0_legacy",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        macro_only_weights=True,
        obs_zero_mask=None,
    )
    l1_dir, _ = _make_dummy_policy(
        tmp_path, name="live_l1", level="level1", obs_width=base_dim, action_width=L1_ACTION_DIM, num_rays=num_rays
    )
    l0_masked_model = load_core_model(l0_masked_dir)
    l0_legacy_model = load_core_model(l0_legacy_dir)
    l1_base_model = load_core_model(l1_dir)
    stacked_masked = replace(l1_base_model, lower=l0_masked_model)
    stacked_legacy = replace(l1_base_model, lower=l0_legacy_model)

    obs_rich = Observation(
        time=12.0,
        player=1,
        position=(200.0, 80.0, 0.0),
        health=100,
        view=(0.0, 0.0),
        nav_area=0,
        body=BodyState(has_light=True, light_on=True, in_zone=True),
        objective=ObjectiveState(
            index=1,
            position=(500.0, 80.0, 0.0),
            captured_fraction=0.8,
            contested=True,
            counterattack=True,
            cache_health=75.0,
            is_cache=True,
            round_left=225.0,
            counterattack_left=60.0,
        ),
    )
    obs_clean = replace(
        obs_rich,
        body=BodyState(has_light=True, light_on=True, in_zone=False),
        objective=ObjectiveState(
            index=0,
            position=(500.0, 80.0, 0.0),
            captured_fraction=0.0,
            contested=False,
            counterattack=False,
            cache_health=100.0,
            is_cache=False,
            round_left=900.0,
            counterattack_left=0.0,
        ),
    )

    l1_vec = np.asarray(input_vectors([obs_rich], TEAM_SECURITY, spec, l1_base_model))
    l0_masked_vec = np.asarray(input_vectors([obs_rich], TEAM_SECURITY, spec, l0_masked_model))
    l0_legacy_vec = np.asarray(input_vectors([obs_rich], TEAM_SECURITY, spec, l0_legacy_model))

    # L1 and legacy L0 retain macro channels; new L0 zeros them while keeping light channels (28, 29).
    assert bool(np.any(l1_vec[:, list(L0_MACRO_OBS_INDICES)] != 0.0))
    np.testing.assert_array_equal(l0_legacy_vec, l1_vec)
    assert np.all(l0_masked_vec[:, list(L0_MACRO_OBS_INDICES)] == 0.0)
    assert float(l0_masked_vec[0, 28]) == 1.0
    assert float(l0_masked_vec[0, 29]) == 1.0
    np.testing.assert_array_equal(l0_masked_vec, np.asarray(mask_l0_macro_obs(jnp.asarray(l1_vec))))

    # CorePlayers.act_lower masks for new L0 and does not mask for legacy L0 without obs_zero_mask.
    fresh = np.ones((32,), dtype=np.bool_)
    rich_batch: list[Any] = [obs_rich] * 32
    clean_batch: list[Any] = [obs_clean] * 32
    zero_l1_act = np.zeros((32, L1_ACTION_DIM), dtype=np.float32)

    players_masked = CorePlayers(stacked_masked, sim_map)
    hidden_m = players_masked.no_memory(stacked_masked.lower)
    directives_m = players_masked.anchor_directives(rich_batch, zero_l1_act)
    act_m_rich, h_m_rich = players_masked.act_lower(rich_batch, hidden_m, fresh, directives_m)
    act_m_clean, h_m_clean = players_masked.act_lower(clean_batch, hidden_m, fresh, directives_m)
    np.testing.assert_array_equal(act_m_rich, act_m_clean)
    np.testing.assert_array_equal(h_m_rich, h_m_clean)

    players_legacy = CorePlayers(stacked_legacy, sim_map)
    hidden_l = players_legacy.no_memory(stacked_legacy.lower)
    directives_l = players_legacy.anchor_directives(rich_batch, zero_l1_act)
    act_l_rich, _ = players_legacy.act_lower(rich_batch, hidden_l, fresh, directives_l)
    act_l_clean, _ = players_legacy.act_lower(clean_batch, hidden_l, fresh, directives_l)
    assert float(np.max(np.abs(act_l_rich - act_l_clean))) > 1e-5
