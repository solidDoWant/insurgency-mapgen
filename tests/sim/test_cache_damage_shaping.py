"""CPU unit tests for weapon-cache destruction outcome reward shaping and exam metrics."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    DenseRewardShaping,
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
)
from mapgen.sim.core.exams_metrics import (
    CoreExamMetrics,
    _aggregate_exam_metrics,
    _ExamBatchOut,
    _metrics_from_batch_out,
)
from mapgen.sim.core.explosives import sample_kit_frag_stock
from mapgen.sim.core.hierarchy_joint import build_lower_trainer_config
from mapgen.sim.core.objectives import DEFAULT_INITIAL_CACHE_HEALTH, ObjectiveRules
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY
from mapgen.sim.core.step import randomize_episode_stage, sim_reset
from mapgen.sim.core.train_runner import CoreTrainConfig, default_training_map_spec
from mapgen.sim.core.train_runner_config import _build_checkpoint_extra_meta


def _zero_step_info(batch_size: int, num_agents: int) -> dict[str, jax.Array]:
    return {
        "damage_dealt": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "deaths": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "team_damage": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "team_kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "stage_captured": jnp.zeros((batch_size,), dtype=jnp.bool_),
    }


def test_cache_damage_scale_default_and_validation() -> None:
    """Default cache_damage_scale is 0.005 (symmetric with 0.5 capture over 100 HP) and rejects negative values."""
    assert DEFAULT_DENSE_SHAPING.cache_damage_scale == pytest.approx(0.005)
    assert DenseRewardShaping(cache_damage_scale=0.0).cache_damage_scale == 0.0

    with pytest.raises(ValueError, match="cache_damage_scale"):
        DenseRewardShaping(cache_damage_scale=-0.001)


def test_cache_damage_shaping_attacker_defender_clamping_and_zero_scale() -> None:
    """Cache damage pays signed outcome reward clamped to remaining cache_health in single and per-agent shaping."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    base, _ = sim_reset(jax.random.PRNGKey(7), spec.tables, spec.config, batch_size=4, rules=spec.rules)
    teams = jnp.broadcast_to(
        jnp.asarray([TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT], dtype=jnp.int8)[None, :],
        (4, 4),
    )
    alive_all = jnp.ones((4, 4), dtype=jnp.bool_)
    prev_state = base._replace(
        agents=base.agents._replace(team=teams, alive=alive_all, active_mask=alive_all),
        objectives=base.objectives._replace(
            cache_health=jnp.asarray([100.0, 40.0, 0.0, 100.0], dtype=jnp.float32),
        ),
    )
    next_state = prev_state

    # Lane 0: 30 damage on 100 HP -> 30 effective
    # Lane 1: 200 overkill on 40 HP -> clamped to 40 effective
    # Lane 2: 50 damage on 0 HP -> clamped to 0 effective
    # Lane 3: negative raw damage -> clamped to 0 effective
    info = {
        **_zero_step_info(4, 4),
        "cache_damage": jnp.asarray([30.0, 200.0, 50.0, -10.0], dtype=jnp.float32),
    }
    shaping = DenseRewardShaping(cache_damage_scale=0.015, ammo_round_cost=0.0, stuck_wall_cost=0.0)
    expected_eff = np.asarray([30.0, 40.0, 0.0, 0.0], dtype=np.float32)
    expected_att = 0.015 * expected_eff
    expected_def = -expected_att

    rew_att = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_att, expected_att, atol=1e-6)

    rew_def = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=2,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_def, expected_def, atol=1e-6)

    rew_per_agent = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_per_agent[:, 0], expected_att, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 1], expected_att, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 2], expected_def, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 3], expected_def, atol=1e-6)

    # cache_damage_scale == 0.0 yields zero cache reward for both functions.
    zero_shaping = DenseRewardShaping(cache_damage_scale=0.0, ammo_round_cost=0.0, stuck_wall_cost=0.0)
    rew_zero_single = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=zero_shaping,
            tables=spec.tables,
        )
    )
    rew_zero_pa = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            info,
            attacking_team=TEAM_SECURITY,
            shaping=zero_shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_zero_single, 0.0, atol=1e-6)
    np.testing.assert_allclose(rew_zero_pa, 0.0, atol=1e-6)

    # Missing cache_damage key in step_info defaults cleanly to 0.0.
    no_cache_info = _zero_step_info(4, 4)
    rew_missing_single = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            no_cache_info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    rew_missing_pa = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            no_cache_info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_missing_single, 0.0, atol=1e-6)
    np.testing.assert_allclose(rew_missing_pa, 0.0, atol=1e-6)


def test_exam_metrics_summarizes_and_aggregates_cache_damage_per_episode() -> None:
    """CoreExamMetrics computes and episode-weight-averages cache_damage_per_episode."""
    zeros = jnp.zeros((2,), dtype=jnp.float32)
    batch = _ExamBatchOut(
        won=zeros,
        total_reward=zeros,
        kills=zeros,
        team_kills=zeros,
        deaths=zeros,
        objectives=zeros,
        damage_dealt=zeros,
        extreme_pitch_ticks=zeros,
        alive_ticks=jnp.ones((2,), dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=zeros,
        no_vis_alive_ticks=zeros,
        aim_yaw_error_sum=zeros,
        aim_pitch_error_sum=zeros,
        aim_visible_ticks=zeros,
        empty_mag_reload_ticks=zeros,
        empty_mag_ticks=zeros,
        cache_damage=jnp.asarray([100.0, 50.0], dtype=jnp.float32),
    )
    m1 = _metrics_from_batch_out(batch, episodes=2)
    assert m1.cache_damage_per_episode == pytest.approx(75.0)

    m2 = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=0.0,
        kills_per_episode=0.0,
        deaths_per_episode=0.0,
        lives_ratio=0.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=0.0,
        episodes=6,
        cache_damage_per_episode=15.0,
    )
    agg = _aggregate_exam_metrics([m1, m2])
    assert agg.cache_damage_per_episode == pytest.approx((75.0 * 2 + 15.0 * 6) / 8)


def test_default_initial_cache_health_is_200() -> None:
    """Default weapon-cache health matches real Insurgency (200 HP = 2 frags or 1 incendiary/C4)."""
    assert float(DEFAULT_INITIAL_CACHE_HEALTH) == pytest.approx(200.0)
    assert ObjectiveRules().initial_cache_health == pytest.approx(200.0)


def test_lower_ent_coef_defaults_validation_and_joint_trainer_wiring() -> None:
    """CoreTrainConfig defaults lower_ent_coef=0.0012 and wires it into build_lower_trainer_config."""
    cfg = CoreTrainConfig(ent_coef=0.01)
    assert cfg.lower_ent_coef == pytest.approx(0.0012)
    assert cfg.cache_stage_prob == pytest.approx(0.0)

    with pytest.raises(ValueError, match="lower_ent_coef"):
        CoreTrainConfig(lower_ent_coef=-0.001)
    with pytest.raises(ValueError, match="cache_stage_prob"):
        CoreTrainConfig(cache_stage_prob=-0.1)
    with pytest.raises(ValueError, match="cache_stage_prob"):
        CoreTrainConfig(cache_stage_prob=1.1)

    stub_policy = SimpleNamespace(
        meta={
            "config": {
                "value_mode": "popart",
                "action_dist": "hybrid_bernoulli",
                "binary_action_indices": [6, 7, 8, 9, 10, 11, 12, 13],
            }
        },
        params=SimpleNamespace(
            enc_b1=jnp.zeros((16,), dtype=jnp.float32),
            v_b=jnp.zeros((1,), dtype=jnp.float32),
        ),
    )

    lower_cfg = build_lower_trainer_config(stub_policy, cfg, stride=6)  # ty: ignore[invalid-argument-type]
    assert lower_cfg.ent_coef == pytest.approx(0.0012)

    custom_cfg = CoreTrainConfig(ent_coef=0.01, lower_ent_coef=0.0005)
    lower_cfg_custom = build_lower_trainer_config(stub_policy, custom_cfg, stride=6)  # ty: ignore[invalid-argument-type]
    assert lower_cfg_custom.ent_coef == pytest.approx(0.0005)


def test_randomize_episode_stage_cache_stage_prob_curriculum() -> None:
    """cache_stage_prob=1.0 always selects cache stages; 0.0 keeps uniform sampling; no-cache maps fall back."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    # 4 stages: stages 0 & 2 are capture zones (0.0), stages 1 & 3 are weapon caches (1.0).
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 150.0, 0.0],
            [200.0, 0.0, 0.0, 150.0, 1.0],
            [400.0, 0.0, 0.0, 150.0, 0.0],
            [600.0, 0.0, 0.0, 150.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    tables = spec.tables._replace(objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=4, stage_is_cache=(False, True, False, True))
    base, _ = sim_reset(jax.random.PRNGKey(3), tables, spec.config, batch_size=64, rules=rules)

    # cache_stage_prob=1.0 -> every lane lands on stage 1 or 3 with cache_health == 200.0.
    always_cache = randomize_episode_stage(
        jax.random.PRNGKey(11), base, tables, rules, cache_stage_prob=1.0, config=spec.config
    )
    stages_1 = np.asarray(always_cache.objectives.stage)
    assert set(stages_1.tolist()) == {1, 3}
    np.testing.assert_allclose(np.asarray(always_cache.objectives.cache_health), 200.0, atol=1e-5)

    # cache_stage_prob=0.0 -> uniform across all 4 stages.
    uniform = randomize_episode_stage(
        jax.random.PRNGKey(11), base, tables, rules, cache_stage_prob=0.0, config=spec.config
    )
    stages_0 = np.asarray(uniform.objectives.stage)
    assert set(stages_0.tolist()) == {0, 1, 2, 3}

    # Map with no cache stages falls back cleanly to uniform random even when cache_stage_prob=1.0.
    no_cache_zones = obj_zones.at[:, 4].set(0.0)
    no_cache_tables = spec.tables._replace(objective_zones=no_cache_zones)
    no_cache_rules = ObjectiveRules(num_stages=4, stage_is_cache=(False, False, False, False))
    fallback = randomize_episode_stage(
        jax.random.PRNGKey(11), base, no_cache_tables, no_cache_rules, cache_stage_prob=1.0, config=spec.config
    )
    assert set(np.asarray(fallback.objectives.stage).tolist()) == {0, 1, 2, 3}
    np.testing.assert_allclose(np.asarray(fallback.objectives.cache_health), 0.0, atol=1e-5)


def test_attacker_frag_stock_max_and_min_order_hold_ticks_meta() -> None:
    """attacker_frag_stock_max=2 samples {0,1,2} with Support slot 6 <= 1; 0 keeps legacy; meta stores hold ticks."""
    spec = default_training_map_spec(num_agents=16, num_rays=8)
    teams = jnp.broadcast_to(
        jnp.asarray([TEAM_SECURITY] * 8 + [TEAM_INSURGENT] * 8, dtype=jnp.int8)[None, :],
        (256, 16),
    )

    stock_max2 = np.asarray(
        sample_kit_frag_stock(
            jax.random.PRNGKey(19),
            teams,
            spec.tables,
            attacking_team=TEAM_SECURITY,
            attacker_frag_stock_max=2,
        )
    )
    # Non-Support attackers (slots 0..5, 7) cover {0, 1, 2}.
    non_support_att = np.concatenate([stock_max2[:, :6], stock_max2[:, 7:8]], axis=-1)
    assert set(non_support_att.ravel().tolist()) == {0, 1, 2}
    # Support slot 6 is capped at 1 -> {0, 1}.
    assert set(stock_max2[:, 6].tolist()) == {0, 1}

    # attacker_frag_stock_max=0 preserves legacy kit_shares.json (0 or 1, never 2).
    stock_legacy = np.asarray(
        sample_kit_frag_stock(
            jax.random.PRNGKey(19),
            teams,
            spec.tables,
            attacking_team=TEAM_SECURITY,
            attacker_frag_stock_max=0,
        )
    )
    assert set(stock_legacy[:, :8].ravel().tolist()).issubset({0, 1})

    # ObjectiveRules & CoreTrainConfig reject negative attacker_frag_stock_max.
    with pytest.raises(ValueError, match="attacker_frag_stock_max"):
        ObjectiveRules(attacker_frag_stock_max=-1)
    with pytest.raises(ValueError, match="attacker_frag_stock_max"):
        CoreTrainConfig(attacker_frag_stock_max=-1)

    # Checkpoint extra_meta persists min_order_hold_ticks and attacker_frag_stock_max.
    cfg = CoreTrainConfig(min_order_hold_ticks=75, attacker_frag_stock_max=2)
    extra = _build_checkpoint_extra_meta([spec], stride=10, max_ticks=6000, level="level2", cfg=cfg)
    assert extra["min_order_hold_ticks"] == 75
    assert extra["attacker_frag_stock_max"] == 2
