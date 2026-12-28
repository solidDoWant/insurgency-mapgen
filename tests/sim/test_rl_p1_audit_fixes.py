"""Unit tests for RL init bias, exam clock, tick-0 perception, wall avoidance, and PFSP hidden resets."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import FLAT_ACTION_DIM, PICKUP_ACTION_DIM
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.exams import (
    _PolicyStaticMeta,
    _resolve_obs_max_ticks,
    _select_single_agent_flat_actions,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import _ray_wall_avoid_dir
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import SimConfig, bucket_caps_for
from mapgen.sim.core.step import BASE_OBS_DIM, _build_obs, randomize_episode_stage, sim_reset
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    _PfspCarry,
    _PfspLeagueState,
    default_flat_action_init_bias,
    default_training_map_spec,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_trainer_core import ActorCriticParams, RecurrentActorCritic, TrainerConfig


def _dummy_spec(action_dim: int = FLAT_ACTION_DIM, obs_dim: int = 16) -> EnvSpec:
    return EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=2,
        num_agents=2,
        max_episode_steps=100,
    )


def test_action_init_bias_default_none_and_negative_rare_triggers() -> None:
    """Default TrainerConfig keeps zero actor bias; flat-action defaults bias rare triggers negatively."""
    spec = _dummy_spec(FLAT_ACTION_DIM)
    default_cfg = TrainerConfig(horizon=8, hidden_dim=16)
    assert default_cfg.action_init_bias is None
    default_model = RecurrentActorCritic.from_spec(spec, default_cfg)
    default_params = default_model.init_params(jax.random.key(0))
    np.testing.assert_allclose(np.asarray(default_params.pi_b), np.zeros((FLAT_ACTION_DIM,), dtype=np.float32))

    bias = default_flat_action_init_bias()
    assert len(bias) == FLAT_ACTION_DIM
    rare_indices = {7, 8, 9, 10, 12, 13}
    for idx, val in enumerate(bias):
        expected = -1.5 if idx in rare_indices else 0.0
        assert val == pytest.approx(expected)

    biased_cfg = TrainerConfig(horizon=8, hidden_dim=16, action_init_bias=bias)
    biased_model = RecurrentActorCritic.from_spec(spec, biased_cfg)
    biased_params = biased_model.init_params(jax.random.key(1))
    np.testing.assert_allclose(np.asarray(biased_params.pi_b), np.asarray(bias, dtype=np.float32))

    # Sampling from the initialized policy should rarely activate negative-biased triggers (~6.7%).
    zero_feat = jnp.zeros((2048, 16), dtype=jnp.float32)
    sampled, _, _ = biased_model._sample_action(jax.random.key(2), biased_params, zero_feat)
    sampled_np = np.asarray(sampled)
    for idx in rare_indices:
        trigger_rate = float(np.mean(sampled_np[:, idx] > 0.0))
        assert trigger_rate < 0.15, f"channel {idx} triggered at {trigger_rate:.3f}, expected < 0.15"


def test_action_init_bias_beta_and_core_train_config_defaults() -> None:
    """Beta action head mirrors bias onto (alpha, -beta), and CoreTrainConfig selects level-aware defaults."""
    spec = _dummy_spec(FLAT_ACTION_DIM)
    bias = default_flat_action_init_bias()
    beta_cfg = TrainerConfig(horizon=8, hidden_dim=16, action_dist="beta", action_init_bias=bias)
    beta_model = RecurrentActorCritic.from_spec(spec, beta_cfg)
    beta_params = beta_model.init_params(jax.random.key(3))
    expected_beta_b = np.concatenate([np.asarray(bias, dtype=np.float32), -np.asarray(bias, dtype=np.float32)])
    np.testing.assert_allclose(np.asarray(beta_params.pi_b), expected_beta_b)

    core_cfg = CoreTrainConfig()
    rl_default = core_cfg.to_rl_trainer_config()
    assert rl_default.action_init_bias == bias

    rl_pickup = core_cfg.to_rl_trainer_config(level="level0", action_dim=PICKUP_ACTION_DIM)
    assert rl_pickup.action_init_bias is not None
    assert len(rl_pickup.action_init_bias) == PICKUP_ACTION_DIM
    assert rl_pickup.action_init_bias[-1] == 0.0

    rl_l2 = core_cfg.to_rl_trainer_config(level="level2")
    assert rl_l2.action_init_bias is None

    bad_cfg = TrainerConfig(horizon=8, hidden_dim=16, action_init_bias=(0.0, -1.5))
    bad_model = RecurrentActorCritic.from_spec(spec, bad_cfg)
    with pytest.raises(ValueError, match="action_init_bias length"):
        bad_model.init_params(jax.random.key(4))


def test_exam_obs_max_ticks_decoupled_from_rollout_cap() -> None:
    """Exam observation clock uses policy extra_meta max_ticks or rules.round_time_ticks, not 1800."""
    rules = ObjectiveRules(round_time_ticks=9000)
    spec = _dummy_spec(FLAT_ACTION_DIM, obs_dim=16)
    model = RecurrentActorCritic.from_spec(spec, TrainerConfig(horizon=4, hidden_dim=8))
    params = model.init_params(jax.random.key(5))
    obs_norm = init_running_stats((16,))

    def _dummy_act(
        key: jax.Array, obs: jax.Array, h: jax.Array, done: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        del key, obs, done
        return jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32), jnp.zeros((1,), dtype=jnp.float32), h

    policy_with_meta = LoadedCorePolicy(
        params=params,
        obs_norm=obs_norm,
        popart_state=init_popart(),
        meta={"obs_dim": 16, "action_dim": FLAT_ACTION_DIM, "extra_meta": {"max_ticks": 7200}},
        act_fn=_dummy_act,
    )
    assert _resolve_obs_max_ticks(policy_with_meta, rules) == 7200

    policy_without_meta = LoadedCorePolicy(
        params=params,
        obs_norm=obs_norm,
        popart_state=init_popart(),
        meta={"obs_dim": 16, "action_dim": FLAT_ACTION_DIM},
        act_fn=_dummy_act,
    )
    assert _resolve_obs_max_ticks(policy_without_meta, rules) == 9000
    assert _resolve_obs_max_ticks(None, rules) == 9000

    # Verify _select_single_agent_flat_actions feeds obs normalized by obs_max_ticks (not 1800).
    map_spec = default_training_map_spec(num_agents=2, num_rays=4, enable_rays=True)
    state, _ = sim_reset(jax.random.key(6), map_spec.tables, map_spec.config, batch_size=1, rules=rules)
    state_at_900 = state._replace(tick=jnp.asarray([900], dtype=jnp.int32))
    obs_9000 = _build_obs(state_at_900, map_spec.config, max_ticks=9000, tables=map_spec.tables)
    obs_1800 = _build_obs(state_at_900, map_spec.config, max_ticks=1800, tables=map_spec.tables)
    # Channel 30 in BASE_OBS is normalized elapsed tick = tick / max_ticks.
    assert float(obs_9000[0, 0, 30]) == pytest.approx(0.1, abs=1e-5)
    assert float(obs_1800[0, 0, 30]) == pytest.approx(0.5, abs=1e-5)

    # Confirm _select_single_agent_flat_actions accepts obs_max_ticks=9000 and produces distinct output from 1800.
    full_obs_dim = int(obs_9000.shape[-1])
    p_spec = _dummy_spec(FLAT_ACTION_DIM, obs_dim=full_obs_dim)
    p_model = RecurrentActorCritic.from_spec(p_spec, TrainerConfig(horizon=4, hidden_dim=8, use_obs_norm=False))
    p_params = p_model.init_params(jax.random.key(7))
    # Focus the first encoder layer exclusively on the clock channel (index 30) so actions directly reflect clock scale.
    clock_enc_w1 = jnp.zeros_like(p_params.enc_w1).at[30, :].set(1.0)
    p_params = p_params._replace(enc_w1=clock_enc_w1, pi_w=p_params.pi_w * jnp.float32(100.0))
    p_meta = _PolicyStaticMeta(
        obs_dim=full_obs_dim,
        action_dim=FLAT_ACTION_DIM,
        hidden_dim=8,
        use_obs_norm=False,
        obs_clip=10.0,
        action_dist="tanh_gaussian",
        level="level0",
        decision_stride=1,
    )
    carry = SimpleNamespace(
        state=state_at_900,
        policy_hidden=jnp.zeros((1, 8), dtype=jnp.float32),
        lower_hidden=jnp.zeros((1, 1), dtype=jnp.float32),
        last_policy_action=jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32),
    )
    act_9000, _, _, _ = _select_single_agent_flat_actions(
        carry,  # ty: ignore[invalid-argument-type]
        jax.random.key(8),
        map_spec.tables,
        map_spec.config,
        mode="policy",
        obs_max_ticks=9000,
        controlled_agent=0,
        policy_params=p_params,
        policy_obs_norm=init_running_stats((full_obs_dim,)),
        policy_meta=p_meta,
        lower_params=None,
        lower_obs_norm=None,
        lower_meta=None,
    )
    act_1800, _, _, _ = _select_single_agent_flat_actions(
        carry,  # ty: ignore[invalid-argument-type]
        jax.random.key(8),
        map_spec.tables,
        map_spec.config,
        mode="policy",
        obs_max_ticks=1800,
        controlled_agent=0,
        policy_params=p_params,
        policy_obs_norm=init_running_stats((full_obs_dim,)),
        policy_meta=p_meta,
        lower_params=None,
        lower_obs_norm=None,
        lower_meta=None,
    )
    assert not np.allclose(np.asarray(act_9000), np.asarray(act_1800))


def test_sim_reset_populates_tick_zero_perception() -> None:
    """sim_reset populates ray_ring and sight_matrix on tick 0 before building observations."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    # Place both areas inside positive SDF coordinates [0, 64 * cell_size] so all agents get non-zero rays.
    centers = map_spec.tables.area_centers.at[0].set(jnp.asarray([200.0, 200.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([400.0, 200.0, 0.0], dtype=jnp.float32))
    tables = map_spec.tables._replace(
        area_centers=centers,
        spawn_zones=jnp.asarray([[[200.0, 200.0, 0.0], [400.0, 200.0, 0.0]]], dtype=jnp.float32),
        hull_sdf_stand=jnp.full((64, 64), 256.0, dtype=jnp.float32),
    )
    state, obs = sim_reset(jax.random.key(10), tables, map_spec.config, batch_size=2, rules=map_spec.rules)

    ray_dists = np.asarray(state.perception.ray_ring[..., 0])
    assert np.all(ray_dists > 0.0), "tick-0 ray_ring distances should be populated, not zero"

    # Attackers and defenders face each other in open visibility on the 2-area default map.
    sight = np.asarray(state.perception.sight_matrix)
    assert np.any(sight), "tick-0 sight_matrix should detect visible agents at spawn"

    # Ray block in flat obs starts at BASE_OBS_DIM and must match the populated ray_ring.
    obs_rays = np.asarray(obs[:, :, BASE_OBS_DIM : BASE_OBS_DIM + 8 * 3])
    assert np.any(obs_rays != 0.0)


def test_randomize_episode_stage_refreshes_perception() -> None:
    """randomize_episode_stage updates ray_ring and sight_matrix for the randomized stage spawns."""
    base_spec = default_training_map_spec(num_agents=2, num_rays=8, enable_rays=True)
    caps = bucket_caps_for(areas=4, edges=4, agents=2, rays=8)
    config = SimConfig(caps=caps, enable_rays=True)
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[2].set(jnp.asarray([-200.0, 400.0, 0.0], dtype=jnp.float32))
    centers = centers.at[3].set(jnp.asarray([200.0, 400.0, 0.0], dtype=jnp.float32))
    rects = jnp.zeros((caps.areas, 4), dtype=jnp.float32)
    rects = rects.at[0].set(jnp.asarray([-300.0, -100.0, -100.0, 100.0], dtype=jnp.float32))
    rects = rects.at[1].set(jnp.asarray([100.0, -100.0, 300.0, 100.0], dtype=jnp.float32))
    rects = rects.at[2].set(jnp.asarray([-300.0, 300.0, -100.0, 500.0], dtype=jnp.float32))
    rects = rects.at[3].set(jnp.asarray([100.0, 300.0, 300.0, 500.0], dtype=jnp.float32))
    # Areas 0<->1 visible (stage 0); areas 2<->3 NOT visible (stage 1).
    vis = jnp.zeros((caps.areas, caps.areas), dtype=jnp.bool_)
    vis = vis.at[0, 0].set(True).at[1, 1].set(True).at[0, 1].set(True).at[1, 0].set(True)
    vis = vis.at[2, 2].set(True).at[3, 3].set(True)
    walk_dist = jnp.full((caps.areas, caps.areas), 400.0, dtype=jnp.float32)
    walk_dist = walk_dist.at[jnp.arange(caps.areas), jnp.arange(caps.areas)].set(0.0)
    walk_next = jnp.broadcast_to(jnp.arange(caps.areas, dtype=jnp.int32)[None, :], (caps.areas, caps.areas))
    # spawn_zones shape (S, 2, 3): [stage, team (0=att, 1=def), xyz]
    spawn_zones = jnp.asarray(
        [
            [[-200.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
            [[-200.0, 400.0, 0.0], [200.0, 400.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    objective_zones = jnp.asarray(
        [[0.0, 0.0, 0.0, 100.0, 0.0], [0.0, 400.0, 0.0, 100.0, 0.0]],
        dtype=jnp.float32,
    )
    tables = base_spec.tables._replace(
        area_centers=centers,
        area_rects=rects,
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=walk_next,
        walk_dist=walk_dist,
        num_areas=jnp.int32(4),
        num_edges=jnp.int32(0),
        sight_table=vis,
        objective_zones=objective_zones,
        spawn_zones=spawn_zones,
        hull_sdf_stand=jnp.full((64, 64), 256.0, dtype=jnp.float32),
    )
    rules = ObjectiveRules(num_stages=2)
    state, _ = sim_reset(jax.random.key(11), tables, config, batch_size=8, rules=rules)
    assert np.all(np.asarray(state.perception.sight_matrix[:, 0, 1]))

    rand_state = randomize_episode_stage(jax.random.key(12), state, tables, rules, config=config)
    stage_np = np.asarray(rand_state.objectives.stage)
    assert np.any(stage_np == 1), "expected at least one lane randomized to stage 1"

    expected_perc = step_perception(
        jax.random.fold_in(jax.random.key(12), 1),
        rand_state.agents,
        state.perception,
        rand_state.world,
        tables,
        config,
        tick=rand_state.tick,
        gear=rand_state.gear,
    )
    np.testing.assert_array_equal(
        np.asarray(rand_state.perception.sight_matrix), np.asarray(expected_perc.sight_matrix)
    )
    # Lanes moved to stage 1 (non-visible areas 2 and 3) must no longer report stale stage-0 visibility.
    stage1_lanes = stage_np == 1
    assert not np.any(np.asarray(rand_state.perception.sight_matrix)[stage1_lanes, 0, 1])


def test_ray_wall_avoid_dir_uses_world_frame_angles() -> None:
    """_ray_wall_avoid_dir repels along world-frame ray directions regardless of agent yaw."""
    num_rays = 8
    # Ray 0 is along +X in world frame; place a close wall on ray 0 only.
    ray_ring = jnp.ones((1, 4, num_rays, 3), dtype=jnp.float32)
    ray_ring = ray_ring.at[:, :, 0, 0].set(0.05)
    yaws = jnp.asarray([[0.0, 90.0, 180.0, -135.0]], dtype=jnp.float32)

    avoid = np.asarray(_ray_wall_avoid_dir(ray_ring, yaws))
    expected = np.broadcast_to(np.asarray([-1.0, 0.0], dtype=np.float32), (1, 4, 2))
    np.testing.assert_allclose(avoid, expected, atol=1e-5)


def test_pfsp_inject_opponent_resets_opp_hidden_on_swap() -> None:
    """Swapping the active PFSP opponent zeroes opp_hidden; keeping the same snapshot preserves it."""
    spec = _dummy_spec(FLAT_ACTION_DIM, obs_dim=8)
    model = RecurrentActorCritic.from_spec(spec, TrainerConfig(horizon=4, hidden_dim=8))
    p1: ActorCriticParams = model.init_params(jax.random.key(20))
    p2: ActorCriticParams = model.init_params(jax.random.key(21))
    obs_stats = init_running_stats((8,))

    cfg = CoreTrainConfig(iterations=4, batch_size=2, horizon=4, hidden_dim=8, pfsp_pool_size=3, pfsp_mode="hard")
    league = _PfspLeagueState.create(cfg, num_maps=1)
    league.pool = [None, (p1, obs_stats), (p2, obs_stats)]
    # Force deterministic selection via extreme rates: only slot 1 has non-zero weight when mode="hard" is bypassed
    # by testing with a single-slot swap sequence directly.
    nonzero_hidden = jnp.ones((2, 4, 8), dtype=jnp.float32)
    pfsp_carry = _PfspCarry(
        env_state=None,  # ty: ignore[invalid-argument-type]
        opp_params=p1,
        opp_obs_stats=obs_stats,
        use_learned_opp=jnp.bool_(False),
        opp_hidden=nonzero_hidden,
        lower_hidden=jnp.zeros((2, 1), dtype=jnp.float32),
        wins=jnp.zeros((2,), dtype=jnp.float32),
        episodes=jnp.zeros((2,), dtype=jnp.float32),
    )

    class _FakeCarry:
        def __init__(self, env_state: Any) -> None:
            self.env_state = env_state

        def _replace(self, *, env_state: Any) -> _FakeCarry:
            return _FakeCarry(env_state)

    class _FakeTrainState:
        def __init__(self, carry: _FakeCarry) -> None:
            self.carry = carry

        def _replace(self, *, carry: _FakeCarry) -> _FakeTrainState:
            return _FakeTrainState(carry)

    ts = _FakeTrainState(_FakeCarry(pfsp_carry))

    # Find a key that selects slot 1 (swap from initial active_idx=0 -> 1).
    key_slot1 = None
    for seed in range(64):
        k = jax.random.key(100 + seed)
        league_probe = _PfspLeagueState.create(cfg, num_maps=1)
        league_probe.pool = league.pool
        ts_out = league_probe.inject_opponent(k, ts)
        if league_probe.active_idx == 1:
            key_slot1 = k
            assert np.all(np.asarray(ts_out.carry.env_state.opp_hidden) == 0.0)
            # Re-injecting the same slot 1 with non-zero hidden must preserve hidden.
            ts_mid = _FakeTrainState(_FakeCarry(ts_out.carry.env_state._replace(opp_hidden=nonzero_hidden)))
            ts_same = league_probe.inject_opponent(k, ts_mid)
            assert league_probe.active_idx == 1
            np.testing.assert_allclose(np.asarray(ts_same.carry.env_state.opp_hidden), np.asarray(nonzero_hidden))
            break
    assert key_slot1 is not None, "failed to sample PFSP slot 1 within 64 seeds"
