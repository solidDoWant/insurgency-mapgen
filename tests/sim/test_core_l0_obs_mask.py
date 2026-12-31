"""Tests for compact Level-0 observations (physical macro-channel removal) and L1/L2 parity."""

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
    empty_l1_directive,
    eval_frozen_policy_per_agent,
    eval_frozen_policy_single,
    l0_directive_obs_dim,
    make_level2_commander_env_from_map_spec,
)
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY, init_gear_state
from mapgen.sim.core.step import (
    MACRO_OBS_DIM,
    OBS_LAYOUT_VERSION,
    build_obs,
    l0_obs_dim,
    obs_dim,
    sim_reset,
    slice_l0_obs,
)
from mapgen.sim.core.step_obs import L1_C4_ACTIVE_OBS_DIM, ORDNANCE_STOCK_OBS_DIM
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

L1_ONLY_TAIL_DIM = ORDNANCE_STOCK_OBS_DIM + L1_C4_ACTIVE_OBS_DIM + MACRO_OBS_DIM


def _make_dummy_policy(
    tmp_path: Path,
    *,
    name: str,
    level: CoreLevel,
    obs_width: int,
    action_width: int = FLAT_ACTION_DIM,
    num_rays: int = 8,
    macro_only_weights: bool = False,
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
        w1 = jnp.zeros_like(state.params.enc_w1).at[-MACRO_OBS_DIM:, :].set(0.2)
        state = state._replace(
            params=state.params._replace(enc_w1=w1),
            obs_stats=state.obs_stats._replace(
                mean=jnp.zeros((obs_width,), dtype=jnp.float32),
                var=jnp.ones((obs_width,), dtype=jnp.float32),
            ),
        )
    extra_meta: dict[str, Any] = {
        "obs_layout_version": OBS_LAYOUT_VERSION,
        "action_dist": "tanh_gaussian",
    }
    ckpt_dir = tmp_path / name
    save_core_checkpoint(
        ckpt_dir,
        state,
        level=level,
        obs_dim=obs_width,
        action_dim=action_width,
        config=CoreTrainConfig(num_rays=num_rays, hidden_dim=8, action_dist="tanh_gaussian"),
        step=1,
        prng_key=jax.random.PRNGKey(12),
        extra_meta=extra_meta,
    )
    return ckpt_dir, load_core_policy(ckpt_dir)


def test_slice_l0_obs_physically_drops_trailing_macro_channels() -> None:
    """Full obs carries trailing macro channels for L1/L2; slice_l0_obs physically excludes them."""
    assert MACRO_OBS_DIM == 10
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    batch_size = 2
    state, _ = sim_reset(jax.random.PRNGKey(1), spec.tables, spec.config, batch_size=batch_size, rules=spec.rules)

    zones = spec.tables.objective_zones
    assert zones is not None
    custom_zones = jnp.broadcast_to(zones[None, :, :], (batch_size, zones.shape[0], zones.shape[1])).copy()
    custom_zones = custom_zones.at[0, 0, :].set(jnp.asarray([0.0, 0.0, 0.0, 500.0, 0.0], dtype=jnp.float32))
    custom_zones = custom_zones.at[1, 0, :].set(jnp.asarray([0.0, 0.0, 0.0, 500.0, 1.0], dtype=jnp.float32))
    tables = spec.tables._replace(objective_zones=custom_zones)

    agents = state.agents._replace(
        pos=jnp.zeros_like(state.agents.pos),
        team=jnp.asarray(
            [
                [TEAM_INSURGENT, TEAM_SECURITY, TEAM_INSURGENT, TEAM_SECURITY],
                [TEAM_SECURITY, TEAM_INSURGENT, TEAM_SECURITY, TEAM_INSURGENT],
            ],
            dtype=jnp.int8,
        ),
        alive=jnp.ones_like(state.agents.alive),
        active_mask=jnp.ones_like(state.agents.active_mask),
    )
    objectives = state.objectives._replace(
        stage=jnp.asarray([0, 0], dtype=jnp.int16),
        capture_progress=jnp.asarray([0.6, 0.0], dtype=jnp.float32),
        cache_health=jnp.asarray([100.0, 75.0], dtype=jnp.float32),
        counterattack=jnp.asarray([False, True], dtype=jnp.bool_),
        counter_ticks=jnp.asarray([2250, 600], dtype=jnp.int32),
    )
    gear = init_gear_state(
        batch_size,
        spec.config.caps,
        has_light=jnp.ones_like(state.agents.alive),
        has_laser=jnp.zeros_like(state.agents.alive),
    )._replace(light_on=jnp.ones_like(state.agents.alive))
    rich_state = state._replace(agents=agents, objectives=objectives, gear=gear)

    full_obs = build_obs(rich_state, spec.config, max_ticks=300, tables=tables)
    assert full_obs.shape[-1] == obs_dim(spec.config.caps)
    assert obs_dim(spec.config.caps) - l0_obs_dim(spec.config.caps) == L1_ONLY_TAIL_DIM

    # Verify trailing macro block is populated while flashlight channels stay in the L0 prefix.
    macro_block = np.asarray(full_obs[..., -MACRO_OBS_DIM:])
    assert np.any(macro_block != 0.0)
    l0_obs = slice_l0_obs(full_obs, spec.config.caps)
    assert l0_obs.shape == (*full_obs.shape[:-1], l0_obs_dim(spec.config.caps))
    np.testing.assert_array_equal(np.asarray(l0_obs), np.asarray(full_obs[..., :-L1_ONLY_TAIL_DIM]))
    # Siderail channels (28=has_light, 29=has_laser, 30=siderail_on) remain intact in L0 obs.
    np.testing.assert_allclose(np.asarray(l0_obs[:, 0, 28]), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(l0_obs[:, 0, 29]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(l0_obs[:, 0, 30]), 1.0, atol=1e-6)


def test_l0_envs_emit_compact_obs_and_l1_l2_keep_macro_channels() -> None:
    """L0 envs emit compact l0_obs_dim; L1/L2 envs keep trailing macro channels."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    l0_w = l0_obs_dim(spec.config.caps)
    full_w = obs_dim(spec.config.caps)
    assert full_w - l0_w == L1_ONLY_TAIL_DIM

    for include_dir in (False, True):
        env_spec, reset_fn, step_fn = make_level0_env_from_map_spec(
            spec,
            batch_size=2,
            max_ticks=16,
            include_l1_directive=include_dir,
        )
        expected_dim = l0_directive_obs_dim(spec.config.caps) if include_dir else l0_w
        assert env_spec.obs_spec.shape == (expected_dim,)
        st0, obs0 = reset_fn(jax.random.PRNGKey(2), spec.tables)
        assert obs0.shape == (2, expected_dim)
        _, out1 = step_fn(jax.random.PRNGKey(3), st0, jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32), spec.tables)
        assert out1.obs.shape == (2, expected_dim)

    cspec, creset, cstep = make_l0_combat_env_from_map_spec(spec, batch_size=2, max_ticks=16)
    assert cspec.obs_spec.shape == (l0_w,)
    cst0, cobs0 = creset(jax.random.PRNGKey(4), spec.tables)
    assert cobs0.shape == (2, l0_w)
    _, cout1 = cstep(jax.random.PRNGKey(5), cst0, jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32), spec.tables)
    assert cout1.obs.shape == (2, l0_w)

    # L1 and L2 flat envs keep the full obs_dim including macro channels.
    l1_spec, l1_reset, _ = make_level1_env_from_map_spec(spec, batch_size=2, max_ticks=16)
    assert l1_spec.obs_spec.shape == (full_w,)
    _, l1_obs0 = l1_reset(jax.random.PRNGKey(6), spec.tables)
    assert bool(np.any(np.asarray(l1_obs0)[:, -MACRO_OBS_DIM:] != 0.0))

    l2_spec, l2_reset, _ = make_level2_env_from_map_spec(spec, batch_size=2, max_ticks=16)
    assert l2_spec.obs_spec.shape == (full_w,)
    _, l2_obs0 = l2_reset(jax.random.PRNGKey(7), spec.tables)
    assert bool(np.any(np.asarray(l2_obs0)[:, -MACRO_OBS_DIM:] != 0.0))

    cmd_spec, cmd_reset, _ = make_level2_commander_env_from_map_spec(spec, batch_size=2, max_ticks=16)
    _, cmd_obs0 = cmd_reset(jax.random.PRNGKey(8), spec.tables)
    assert cmd_obs0.shape == (2, cmd_spec.obs_spec.shape[0])
    assert bool(np.any(np.asarray(cmd_obs0)[:, -COMMANDER_GLOBAL_DIM:] != 0.0))


def test_frozen_l0_in_hierarchy_and_exams_ignores_macro_ood_while_l1_reacts(tmp_path: Path) -> None:
    """Hierarchy and exams physically slice macro channels before feeding compact L0 policies."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    l0_w = l0_obs_dim(spec.config.caps)
    full_w = obs_dim(spec.config.caps)
    _, l0_pol = _make_dummy_policy(tmp_path, name="l0_compact", level="level0", obs_width=l0_w)
    _, l1_pol = _make_dummy_policy(tmp_path, name="l1_full", level="level1", obs_width=full_w, macro_only_weights=True)

    state, full_obs = sim_reset(jax.random.PRNGKey(13), spec.tables, spec.config, batch_size=2, rules=spec.rules)
    del state
    base_obs = full_obs[:, 0, :]
    ood_obs = base_obs.at[:, -MACRO_OBS_DIM:].set(100.0)
    hidden = jnp.zeros((2, 8), dtype=jnp.float32)
    done = jnp.zeros((2,), dtype=jnp.bool_)

    # Frozen L0 in hierarchy is invariant to arbitrary +100 macro spikes.
    a_l0_base, _ = eval_frozen_policy_single(l0_pol, base_obs, hidden, done)
    a_l0_ood, _ = eval_frozen_policy_single(l0_pol, ood_obs, hidden, done)
    np.testing.assert_allclose(np.asarray(a_l0_base), np.asarray(a_l0_ood), atol=0.0)

    # L1 still observes the trailing macro block and reacts.
    a_l1_base, _ = eval_frozen_policy_single(l1_pol, base_obs, hidden, done)
    a_l1_ood, _ = eval_frozen_policy_single(l1_pol, ood_obs, hidden, done)
    assert float(np.max(np.abs(np.asarray(a_l1_base) - np.asarray(a_l1_ood)))) > 1e-4

    # Per-agent frozen eval and exam eval both slice macro channels for compact L0.
    obs_all_ood = full_obs.at[:, :, -MACRO_OBS_DIM:].set(100.0)
    hidden_all = jnp.zeros((2, spec.config.caps.agents, 8), dtype=jnp.float32)
    pa_base, _ = eval_frozen_policy_per_agent(l0_pol, full_obs, hidden_all, done)
    pa_ood, _ = eval_frozen_policy_per_agent(l0_pol, obs_all_ood, hidden_all, done)
    np.testing.assert_allclose(np.asarray(pa_base), np.asarray(pa_ood), atol=0.0)

    l0_meta = _extract_policy_meta(l0_pol)
    ex_base, _ = _eval_policy_step(l0_pol.params, l0_pol.obs_norm, base_obs, hidden, done_b=done, p_meta=l0_meta)
    ex_ood, _ = _eval_policy_step(l0_pol.params, l0_pol.obs_norm, ood_obs, hidden, done_b=done, p_meta=l0_meta)
    np.testing.assert_allclose(np.asarray(ex_base), np.asarray(ex_ood), atol=0.0)


def test_live_core_policy_and_players_use_compact_l0_and_full_l1(tmp_path: Path) -> None:
    """Live input_vectors and CorePlayers emit compact l0_obs_dim for L0 and full obs_dim for L1."""
    sim_map = replace(_corridor_simmap(), doors=())
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=8)
    l0_w = l0_obs_dim(spec.config.caps)
    full_w = obs_dim(spec.config.caps)

    num_rays = int(spec.config.caps.rays)
    l0_dir, _ = _make_dummy_policy(
        tmp_path, name="live_l0", level="level0", obs_width=l0_w + L1_DIRECTIVE_DIM, num_rays=num_rays
    )
    l1_dir, _ = _make_dummy_policy(
        tmp_path, name="live_l1", level="level1", obs_width=full_w, action_width=L1_ACTION_DIM, num_rays=num_rays
    )
    l0_model = load_core_model(l0_dir)
    l1_model = load_core_model(l1_dir)
    l1_with_l0 = replace(l1_model, lower=l0_model)

    live_obs = Observation(
        time=10.0,
        player=1,
        position=(200.0, 80.0, 0.0),
        health=100,
        view=(0.0, 0.0),
        nav_area=0,
        body=BodyState(in_zone=True, has_light=True, light_on=True),
        objective=ObjectiveState(
            index=2,
            position=(500.0, 80.0, 0.0),
            captured_fraction=0.75,
            contested=True,
            counterattack=True,
            is_cache=True,
            cache_health=60.0,
            round_left=300.0,
            counterattack_left=45.0,
        ),
    )
    l1_vec = np.asarray(input_vectors([live_obs], TEAM_SECURITY, spec, l1_model))
    l0_vec = np.asarray(input_vectors([live_obs], TEAM_SECURITY, spec, l0_model))

    assert l1_vec.shape == (1, full_w)
    assert l0_vec.shape == (1, l0_w)
    np.testing.assert_array_equal(l0_vec, l1_vec[:, :-L1_ONLY_TAIL_DIM])
    assert bool(np.any(l1_vec[:, -MACRO_OBS_DIM:] != 0.0))

    # CorePlayers.act_lower works seamlessly with compact L0 + 8-dim L1 directive.
    players = CorePlayers(l1_with_l0, sim_map)
    batch_obs = [live_obs] * 32
    fresh = np.ones((32,), dtype=np.bool_)
    directives = jax.tree.map(lambda x: x[:, 0], empty_l1_directive(32, 1))
    act, _ = players.act_lower(batch_obs, players.no_memory(l0_model), fresh, directives)
    assert act.shape == (32, FLAT_ACTION_DIM)
    assert np.all(np.isfinite(np.asarray(act)))

    # Checkpoint extra_meta no longer writes obs_zero_mask.
    l0_extra = _build_checkpoint_extra_meta([spec], stride=1, max_ticks=300, level="level0")
    assert "obs_zero_mask" not in l0_extra
    assert l0_extra["obs_layout_version"] == OBS_LAYOUT_VERSION
