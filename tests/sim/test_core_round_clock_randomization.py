"""Tests for training round-clock randomization across core adapters and trainer."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    make_level0_env,
    make_level0_env_from_map_spec,
    make_level1_env,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
)
from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.hierarchy import make_level2_commander_env_from_map_spec
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    TEAM_SECURITY,
    SimConfig,
    SimState,
    SimStaticTables,
    bucket_caps_for,
)
from mapgen.sim.core.step import (
    MACRO_OBS_DIM,
    build_obs,
    idle_sim_action,
    l0_obs_dim,
    obs_dim,
    randomize_episode_round_clock,
    randomize_episode_stage,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.train_runner import CoreTrainConfig, train_level1_core

# Macro channels are appended after the compact L0 prefix in obs_v3:
# [team_code, stage, cap, cache, counterattack, round_time_rem, ...].
_MACRO_ROUND_TIME_REM_OFFSET = 5


def _make_test_map_spec(
    *,
    num_stages: int = 3,
    num_agents: int = 4,
    num_rays: int = 8,
    enable_rays: bool = True,
    round_time_ticks: int = 9000,
) -> MapSpec:
    """Build a minimal synthetic MapSpec with separated spawns so idle episodes do not end in combat."""
    n_areas = max(4, num_stages * 2)
    caps = bucket_caps_for(areas=n_areas, edges=n_areas * 2, agents=num_agents, rays=num_rays)

    centers = np.zeros((caps.areas, 3), dtype=np.float32)
    rects = np.zeros((caps.areas, 4), dtype=np.float32)
    heights = np.zeros((caps.areas, 2), dtype=np.float32)
    for i in range(n_areas):
        x = float(i) * 400.0
        centers[i] = (x, 0.0, 0.0)
        rects[i] = (x - 100.0, -100.0, x + 100.0, 100.0)
        heights[i] = (0.0, 128.0)

    walk_dist = np.full((caps.areas, caps.areas), np.inf, dtype=np.float32)
    walk_next = np.full((caps.areas, caps.areas), -1, dtype=np.int32)
    for i in range(n_areas):
        for j in range(n_areas):
            walk_dist[i, j] = abs(float(i - j)) * 400.0
            walk_next[i, j] = i if i == j else i + (1 if j > i else -1)

    sight = np.ones((caps.areas, caps.areas), dtype=np.bool_)
    stage_is_cache = tuple(s == num_stages - 1 and num_stages > 1 for s in range(num_stages))
    spawn_zones = np.zeros((num_stages, 2, 3), dtype=np.float32)
    objective_zones = np.zeros((num_stages, 5), dtype=np.float32)
    for s in range(num_stages):
        att_x = float(2 * s) * 400.0
        def_x = float(2 * s + 1) * 400.0
        spawn_zones[s, 0] = (att_x, 0.0, 0.0)
        spawn_zones[s, 1] = (def_x, 0.0, 0.0)
        objective_zones[s] = (def_x, 0.0, 0.0, 128.0, 1.0 if stage_is_cache[s] else 0.0)

    tables = SimStaticTables(
        area_centers=jnp.asarray(centers),
        area_rects=jnp.asarray(rects),
        area_heights=jnp.asarray(heights),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.asarray(walk_next),
        walk_dist=jnp.asarray(walk_dist),
        num_areas=jnp.int32(n_areas),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.asarray(sight),
        weapon_tables=default_ballistics_tables(),
        objective_zones=jnp.asarray(objective_zones),
        spawn_zones=jnp.asarray(spawn_zones),
    )
    config = SimConfig(caps=caps, dt=0.1, enable_rays=enable_rays)
    rules = ObjectiveRules(
        num_stages=num_stages,
        stage_is_cache=stage_is_cache,
        attacking_team=TEAM_SECURITY,
        round_time_ticks=round_time_ticks,
        counterattack_disable=False,
        counterattack_duration_ticks=650,
    )
    return MapSpec(
        map_name="clock_rand_test",
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=jnp.zeros((2,), dtype=jnp.float32),
        cell_size=16.0,
        wall_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        cover_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        valid_area_count=n_areas,
        valid_edge_count=0,
        valid_door_count=0,
        valid_breakable_count=0,
    )


def test_randomize_episode_round_clock_spans_range_without_premature_timeout() -> None:
    """Randomized round clock covers [0, 1] with healthy std and never triggers premature timeout."""
    spec = _make_test_map_spec(num_stages=1, num_agents=2, num_rays=4, enable_rays=False, round_time_ticks=9000)
    batch_size = 256
    max_ticks = 600

    state, _ = sim_reset(jax.random.PRNGKey(0), spec.tables, spec.config, batch_size=batch_size, rules=spec.rules)
    rand_state = randomize_episode_round_clock(jax.random.PRNGKey(42), state, spec.rules, max_ticks=max_ticks)
    ticks = np.asarray(rand_state.objectives.counter_ticks, dtype=np.int32)
    assert int(ticks.min()) >= max_ticks + 1
    assert int(ticks.max()) <= spec.rules.round_time_ticks

    round_time_idx = obs_dim(spec.config.caps) - MACRO_OBS_DIM + _MACRO_ROUND_TIME_REM_OFFSET
    obs = build_obs(rand_state, spec.config, max_ticks=max_ticks, tables=spec.tables)
    rem = np.asarray(obs[:, 0, round_time_idx], dtype=np.float32)
    assert float(rem.min()) < 0.12
    assert float(rem.max()) > 0.95
    assert 0.22 <= float(rem.std()) <= 0.31

    # Stepping a full short episode with a lane at the minimum sampled clock (max_ticks + 1)
    # must never prematurely trigger OUTCOME_TIMEOUT; it truncates cleanly at tick == max_ticks.
    short_max = 40
    min_state = rand_state._replace(
        objectives=rand_state.objectives._replace(counter_ticks=jnp.full((batch_size,), short_max + 1, dtype=jnp.int32))
    )
    idle_act = idle_sim_action(batch_size, spec.config.caps.agents)

    def _scan_step(
        carry: SimState,
        k: jax.Array,
    ) -> tuple[SimState, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        next_st, out = sim_step(k, carry, idle_act, spec.tables, spec.config, rules=spec.rules, max_ticks=short_max)
        rem_obs = out.obs[:, 0, round_time_idx]
        return next_st, (out.terminated, out.truncated, next_st.objectives.outcome, rem_obs)

    _, (term_hist, trunc_hist, outcome_hist, rem_hist) = jax.lax.scan(
        _scan_step,
        min_state,
        jax.random.split(jax.random.PRNGKey(7), short_max),
    )
    assert not bool(jnp.any(term_hist))
    assert not bool(jnp.any(outcome_hist == jnp.int8(OUTCOME_TIMEOUT)))
    assert bool(jnp.all(outcome_hist[-1] == jnp.int8(OUTCOME_ONGOING)))
    assert not bool(jnp.any(trunc_hist[:-1]))
    assert bool(jnp.all(trunc_hist[-1]))
    assert float(rem_hist[-1, 0]) < 0.001


def test_randomize_episode_round_clock_handles_full_length_and_counterattack_and_disabled() -> None:
    """Handles max_ticks=None, preserves counterattack timers, and is a no-op when clock is disabled."""
    spec = _make_test_map_spec(num_stages=3, num_agents=4, num_rays=4, enable_rays=False, round_time_ticks=9000)
    batch_size = 128

    # max_ticks=None (full-round episode) still randomizes across [10%, 100%] of round_time_ticks.
    state, _ = sim_reset(jax.random.PRNGKey(1), spec.tables, spec.config, batch_size=batch_size, rules=spec.rules)
    full_rand = randomize_episode_round_clock(jax.random.PRNGKey(2), state, spec.rules, max_ticks=None)
    ticks_full = np.asarray(full_rand.objectives.counter_ticks, dtype=np.int32)
    assert int(ticks_full.min()) >= 900
    assert int(ticks_full.max()) <= 9000
    rem_full = ticks_full.astype(np.float32) * spec.config.dt / 900.0
    assert 0.22 <= float(rem_full.std()) <= 0.30

    # Combined with randomize_episode_stage: counterattack lanes keep counterattack_duration_ticks.
    staged = randomize_episode_stage(jax.random.PRNGKey(3), state, spec.tables, spec.rules, config=spec.config)
    staged_and_clocked = randomize_episode_round_clock(jax.random.PRNGKey(4), staged, spec.rules, max_ticks=600)
    ctr = np.asarray(staged_and_clocked.objectives.counterattack, dtype=np.bool_)
    ctr_ticks = np.asarray(staged_and_clocked.objectives.counter_ticks, dtype=np.int32)
    assert bool(np.any(ctr))
    assert bool(np.any(~ctr))
    assert np.all(ctr_ticks[ctr] == spec.rules.counterattack_duration_ticks)
    assert int(ctr_ticks[~ctr].min()) >= 601
    assert float(np.std(ctr_ticks[~ctr].astype(np.float32) * spec.config.dt / 900.0)) > 0.20

    # round_time_ticks=0 (disabled clock) is a no-op.
    no_clock_rules = ObjectiveRules(num_stages=1, round_time_ticks=0)
    st0 = state._replace(objectives=state.objectives._replace(counter_ticks=jnp.zeros((batch_size,), dtype=jnp.int32)))
    st1 = randomize_episode_round_clock(jax.random.PRNGKey(6), st0, no_clock_rules, max_ticks=600)
    assert np.array_equal(np.asarray(st0.objectives.counter_ticks), np.asarray(st1.objectives.counter_ticks))


def test_adapters_round_clock_randomization_and_deterministic_default() -> None:
    """L0/L1/L2 adapters randomize round_time_rem when enabled and stay deterministic by default."""
    spec = _make_test_map_spec(num_stages=3, num_agents=4, num_rays=8, enable_rays=True, round_time_ticks=9000)
    batch_size = 64
    max_ticks = 600
    key = jax.random.PRNGKey(11)

    # Default (randomize_round_clock=False) is bit-identical to explicit False and starts at full clock (1.0).
    _, reset_l0_def, _ = make_level0_env(
        spec.tables, spec.config, batch_size=batch_size, rules=spec.rules, max_ticks=max_ticks
    )
    _, reset_l0_off, _ = make_level0_env(
        spec.tables,
        spec.config,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        randomize_round_clock=False,
    )
    s_def, o_def = jax.jit(reset_l0_def)(key, spec.tables)
    s_off, o_off = jax.jit(reset_l0_off)(key, spec.tables)
    round_time_idx = obs_dim(spec.config.caps) - MACRO_OBS_DIM + _MACRO_ROUND_TIME_REM_OFFSET
    assert np.array_equal(np.asarray(o_def), np.asarray(o_off))
    assert np.array_equal(np.asarray(s_def.objectives.counter_ticks), np.asarray(s_off.objectives.counter_ticks))
    assert np.all(np.asarray(s_def.objectives.counter_ticks) == spec.rules.round_time_ticks)
    assert o_def.shape[-1] == l0_obs_dim(spec.config.caps)

    # L0 with randomize_round_clock=True randomizes state counter_ticks while excluding trailing macro obs.
    _, reset_l0_on, step_l0_on = make_level0_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=max_ticks, randomize_round_clock=True
    )
    s_l0, o_l0 = jax.jit(reset_l0_on)(key, spec.tables)
    assert o_l0.shape[-1] == l0_obs_dim(spec.config.caps)
    assert float(np.std(np.asarray(s_l0.objectives.counter_ticks, dtype=np.float32) * 0.1 / 900.0)) > 0.22
    assert int(jnp.min(s_l0.objectives.counter_ticks)) >= max_ticks + 1
    # Step once to verify step_fn works cleanly with randomized clock.
    _, out_l0 = jax.jit(step_l0_on)(
        jax.random.PRNGKey(12), s_l0, jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32), spec.tables
    )
    assert bool(jnp.all(jnp.isfinite(out_l0.obs)))
    assert not bool(jnp.any(out_l0.terminated))

    # L1 single-agent and full-team with randomize_round_clock=True.
    _, reset_l1, _ = make_level1_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=max_ticks, randomize_round_clock=True
    )
    _, o_l1 = jax.jit(reset_l1)(key, spec.tables)
    assert float(np.std(np.asarray(o_l1[:, round_time_idx]))) > 0.22

    _, reset_l1_team, _ = make_level1_env(
        spec.tables,
        spec.config,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        control_full_team=True,
        randomize_round_clock=True,
    )
    _, o_l1_team = jax.jit(reset_l1_team)(key, spec.tables)
    assert float(np.std(np.asarray(o_l1_team[:, round_time_idx]))) > 0.22

    # L2 flat and commander with randomize_round_clock=True.
    _, reset_l2_flat, _ = make_level2_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=max_ticks, randomize_round_clock=True
    )
    _, o_l2_flat = jax.jit(reset_l2_flat)(key, spec.tables)
    assert float(np.std(np.asarray(o_l2_flat[:, round_time_idx]))) > 0.22

    _, reset_l2_cmd, _ = make_level2_commander_env_from_map_spec(
        spec, batch_size=batch_size, max_ticks=max_ticks, randomize_round_clock=True
    )
    hier_s, o_l2_cmd = jax.jit(reset_l2_cmd)(key, spec.tables)
    assert bool(jnp.all(jnp.isfinite(o_l2_cmd)))
    assert float(np.std(np.asarray(hier_s.sim_state.objectives.counter_ticks, dtype=np.float32) * 0.1 / 900.0)) > 0.22


def test_core_train_config_defaults_and_training_obs_stats(tmp_path: Path) -> None:
    """CoreTrainConfig defaults randomize_round_clock=True and produces healthy round_time_rem stats."""
    assert CoreTrainConfig().randomize_round_clock is True
    assert CoreTrainConfig(randomize_round_clock=False).randomize_round_clock is False

    spec = _make_test_map_spec(num_stages=1, num_agents=4, num_rays=8, enable_rays=True, round_time_ticks=9000)
    cfg_on = CoreTrainConfig(
        iterations=2,
        batch_size=32,
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        max_ticks=600,
        checkpoint_every=2,
        seed=7,
        randomize_round_clock=True,
    )
    cfg_off = CoreTrainConfig(
        iterations=2,
        batch_size=32,
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        max_ticks=600,
        checkpoint_every=2,
        seed=7,
        randomize_round_clock=False,
    )
    res_on = train_level1_core(spec, tmp_path / "run_on", cfg_on)
    res_off = train_level1_core(spec, tmp_path / "run_off", cfg_off)

    assert res_on.checkpoint_path is not None
    assert res_off.checkpoint_path is not None
    assert json.loads(res_on.run_info_path.read_text(encoding="utf-8"))["randomize_round_clock"] is True
    assert json.loads(res_off.run_info_path.read_text(encoding="utf-8"))["randomize_round_clock"] is False

    pol_on = load_core_policy(res_on.checkpoint_path)
    pol_off = load_core_policy(res_off.checkpoint_path)
    round_time_idx = obs_dim(spec.config.caps) - MACRO_OBS_DIM + _MACRO_ROUND_TIME_REM_OFFSET
    on_std = float(np.sqrt(np.asarray(pol_on.obs_norm.var)[round_time_idx]))
    off_std = float(np.sqrt(np.asarray(pol_off.obs_norm.var)[round_time_idx]))
    assert on_std > 0.18
    assert off_std < 0.01
