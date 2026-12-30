"""Tests for L0 synthetic directive obedience shaping, dry-fire/reload shaping, and directive exams."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.ballistics import RELOAD_NONE
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.exams import (
    _DRY_FIRE_PENALTY,
    _EMPTY_GUN_IDLE_COST,
    _NO_VIS_EXTREME_PITCH_COST,
    _NO_VIS_PITCH_LIMIT_DEG,
    CoreExamConfig,
    _empty_reload_and_dry_fire_shaping,
    evaluate_l0_directive_on_map,
)
from mapgen.sim.core.hierarchy import (
    _DIRECTIVE_UNCOMMANDED_THROW_PENALTY,
    _DIRECTIVE_UTILITY_THROW_REWARD,
    _NO_VIS_EXTREME_PITCH_PENALTY,
    L1Directive,
    _directive_obedience_shaping,
    empty_l1_directive,
)
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    init_empty_state,
)
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
)


def test_directive_obedience_shaping_rewards_progress_and_penalizes_pitch_and_stuck() -> None:
    """Directive shaping rewards advancing toward target_xy and penalizes extreme pitch and stuck walking."""
    caps = BucketCaps(agents=4, areas=4, rays=0)
    prev_state = init_empty_state(jax.random.PRNGKey(0), batch_size=2, caps=caps)
    agents = prev_state.agents._replace(
        alive=jnp.ones((2, 4), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 4), dtype=jnp.bool_),
        team=jnp.full((2, 4), jnp.int8(TEAM_SECURITY), dtype=jnp.int8),
        pos=jnp.zeros((2, 4, 3), dtype=jnp.float32),
        vel=jnp.zeros((2, 4, 3), dtype=jnp.float32),
        yaw=jnp.zeros((2, 4), dtype=jnp.float32),
        pitch=jnp.zeros((2, 4), dtype=jnp.float32),
    )
    prev_state = prev_state._replace(agents=agents)
    directive = L1Directive(
        has_directive=jnp.ones((2, 4), dtype=jnp.bool_),
        target_xy=jnp.broadcast_to(jnp.asarray([500.0, 0.0], dtype=jnp.float32), (2, 4, 2)),
        watch_yaw=jnp.zeros((2, 4), dtype=jnp.float32),
        urgency=jnp.ones((2, 4), dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 4), dtype=jnp.bool_),
    )
    # Lane 0 moves 20u toward target with level pitch and 200 u/s; lane 1 moves away, stares at floor, and is stuck.
    next_pos = agents.pos.at[0, 0, 0].set(20.0).at[1, 0, 0].set(-20.0)
    next_vel = agents.vel.at[0, 0, 0].set(200.0).at[1, 0, 0].set(0.0)
    next_pitch = agents.pitch.at[0, 0].set(0.0).at[1, 0].set(-80.0)
    next_state = prev_state._replace(agents=agents._replace(pos=next_pos, vel=next_vel, pitch=next_pitch))
    action = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0)

    rew = _directive_obedience_shaping(
        prev_state,
        next_state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
    )
    assert float(rew[0]) > 0.02
    assert float(rew[1]) < -0.02


def test_empty_reload_and_dry_fire_shaping() -> None:
    """Dry-firing an empty clip is penalized and completing an empty-clip reload has no bonus."""
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(1), batch_size=3, caps=caps)
    w = base.agents.weapon._replace(
        ammo_in_clip=jnp.asarray([[0, 30], [0, 30], [5, 30]], dtype=jnp.int16),
        ammo_reserve=jnp.asarray([[60, 60], [60, 60], [60, 60]], dtype=jnp.int16),
        slot=jnp.zeros((3, 2), dtype=jnp.int8),
        reload_kind=jnp.full((3, 2), jnp.int8(RELOAD_NONE), dtype=jnp.int8),
    )
    prev_state = base._replace(agents=base.agents._replace(alive=jnp.ones((3, 2), dtype=jnp.bool_), weapon=w))
    # Lane 0: dry-fires with empty clip; Lane 1: completes empty reload (0 -> 30); Lane 2: non-empty reload (5 -> 30).
    next_clip = jnp.asarray([[0, 30], [30, 30], [30, 30]], dtype=jnp.int16)
    next_state = prev_state._replace(agents=prev_state.agents._replace(weapon=w._replace(ammo_in_clip=next_clip)))
    action = jnp.zeros((3, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, 9].set(1.0)

    rew = _empty_reload_and_dry_fire_shaping(prev_state, next_state, action, controlled_agent=0)
    assert abs(float(rew[0]) - (_DRY_FIRE_PENALTY + _EMPTY_GUN_IDLE_COST)) < 1e-6
    assert float(rew[1]) == 0.0
    assert float(rew[2]) == 0.0


def test_smooth_no_vis_pitch_penalty_in_directive_shaping() -> None:
    """Directive shaping gives zero pitch penalty within +/-15 deg or with sight, growing smoothly to +/-89 deg."""
    pitches = [0.0, 15.0, -15.0, 20.0, 45.0, 70.0, 89.0, -89.0, -89.0]
    batch_size = len(pitches)
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(2), batch_size=batch_size, caps=caps)
    teams = jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2))
    sight = jnp.zeros((batch_size, 2, 2), dtype=jnp.bool_).at[8, 0, 1].set(True)
    agents = base.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=teams,
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32).at[:, 0].set(jnp.asarray(pitches, dtype=jnp.float32)),
    )
    prev_state = base._replace(agents=agents, perception=base.perception._replace(sight_matrix=sight))
    next_state = prev_state
    directive = empty_l1_directive(batch_size, 2)
    action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    rew = _directive_obedience_shaping(prev_state, next_state, directive, action, controlled_agent=0, scale=1.0)
    vals = [float(v) for v in jax.device_get(rew)]

    assert vals[0] == 0.0
    assert vals[1] == 0.0
    assert vals[2] == 0.0
    assert vals[8] == 0.0
    assert 0.0 > vals[3] > vals[4] > vals[5] > vals[6]
    assert abs(vals[6] - vals[7]) < 1e-7
    expected_89 = _NO_VIS_EXTREME_PITCH_PENALTY * ((89.0 - _NO_VIS_PITCH_LIMIT_DEG) / (90.0 - _NO_VIS_PITCH_LIMIT_DEG))
    assert abs(vals[6] - expected_89) < 1e-6


def test_smooth_no_vis_pitch_penalty_in_l0_combat_shaping() -> None:
    """L0 combat shaping gives zero pitch penalty within +/-15 deg or with sight, growing smoothly to +/-89 deg."""
    pitches = [0.0, 15.0, -15.0, 20.0, 45.0, 70.0, 89.0, -89.0, -89.0]
    batch_size = len(pitches)
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(3), batch_size=batch_size, caps=caps)
    teams = jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2))
    sight = jnp.zeros((batch_size, 2, 2), dtype=jnp.bool_).at[8, 0, 1].set(True)
    w = base.agents.weapon._replace(
        ammo_in_clip=jnp.full((batch_size, 2), jnp.int16(30), dtype=jnp.int16),
        ammo_reserve=jnp.full((batch_size, 2), jnp.int16(60), dtype=jnp.int16),
        slot=jnp.zeros((batch_size, 2), dtype=jnp.int8),
        reload_kind=jnp.full((batch_size, 2), jnp.int8(RELOAD_NONE), dtype=jnp.int8),
    )
    agents = base.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=teams,
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32).at[:, 0].set(jnp.asarray(pitches, dtype=jnp.float32)),
        weapon=w,
    )
    prev_state = base._replace(agents=agents, perception=base.perception._replace(sight_matrix=sight))
    next_state = prev_state
    action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    rew = _empty_reload_and_dry_fire_shaping(prev_state, next_state, action, controlled_agent=0)
    vals = [float(v) for v in jax.device_get(rew)]

    assert vals[0] == 0.0
    assert vals[1] == 0.0
    assert vals[2] == 0.0
    assert vals[8] == 0.0
    assert 0.0 > vals[3] > vals[4] > vals[5] > vals[6]
    assert abs(vals[6] - vals[7]) < 1e-7
    expected_89 = _NO_VIS_EXTREME_PITCH_COST * ((89.0 - _NO_VIS_PITCH_LIMIT_DEG) / (90.0 - _NO_VIS_PITCH_LIMIT_DEG))
    assert abs(vals[6] - expected_89) < 1e-6


def test_evaluate_l0_directive_on_map_reports_progress_and_stuck_walk(tmp_path: Path) -> None:
    """evaluate_l0_directive_on_map evaluates a goal-conditioned L0 policy with fixed objective directives."""
    map_spec = default_training_map_spec()
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=4,
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        checkpoint_every=1,
        include_l1_directive=True,
        seed=7,
    )
    res = train_level0_core([map_spec], tmp_path / "l0", cfg)
    assert res.checkpoint_path is not None
    policy = load_core_policy(res.checkpoint_path)
    metrics = evaluate_l0_directive_on_map(
        map_spec,
        policy,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=20, seed=7),
        control_full_team=True,
    )
    assert metrics.episodes == 2
    assert 0.0 <= metrics.stuck_walk_frac <= 1.0
    assert isinstance(metrics.directive_progress_u, float)


def test_directive_obedience_shaping_utility_intent_frag_throw() -> None:
    """Directive shaping rewards aimed frag throws when utility_intent=True and penalizes uncommanded throws."""
    batch_size = 6
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(4), batch_size=batch_size, caps=caps)
    teams = jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2))
    # Mark enemy visible so no-vis look_rew and pitch_pen are zero, isolating utility_intent obedience cleanly.
    sight = jnp.zeros((batch_size, 2, 2), dtype=jnp.bool_).at[:, 0, 1].set(True)
    # Lanes 0..5:
    # 0: has_dir=True, utility_intent=True, threw aimed at target (yaw=0 deg toward +X) -> +0.25
    # 1: has_dir=True, utility_intent=True, threw aimed 45 deg off target -> +0.25 * cos(45 deg)
    # 2: has_dir=True, utility_intent=True, threw aimed 180 deg away from target -> 0.0
    # 3: has_dir=True, utility_intent=False, threw uncommanded -> -0.05
    # 4: has_dir=False, utility_intent=False, threw with no active directive -> 0.0
    # 5: has_dir=True, utility_intent=True, did not throw -> 0.0
    yaws = jnp.asarray([0.0, 45.0, 180.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    prev_frag = jnp.full((batch_size, 2), jnp.int16(1), dtype=jnp.int16)
    next_frag = jnp.asarray([[0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [1, 1]], dtype=jnp.int16)
    agents = base.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=teams,
        pos=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        vel=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32).at[:, 0].set(yaws),
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        frag_stock=prev_frag,
    )
    prev_state = base._replace(agents=agents, perception=base.perception._replace(sight_matrix=sight))
    next_state = prev_state._replace(agents=agents._replace(frag_stock=next_frag))
    has_dir = (
        jnp.zeros((batch_size, 2), dtype=jnp.bool_)
        .at[:, 0]
        .set(jnp.asarray([True, True, True, True, False, True], dtype=jnp.bool_))
    )
    util_intent = (
        jnp.zeros((batch_size, 2), dtype=jnp.bool_)
        .at[:, 0]
        .set(jnp.asarray([True, True, True, False, False, True], dtype=jnp.bool_))
    )
    directive = L1Directive(
        has_directive=has_dir,
        target_xy=jnp.broadcast_to(jnp.asarray([500.0, 0.0], dtype=jnp.float32), (batch_size, 2, 2)),
        watch_yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        urgency=jnp.ones((batch_size, 2), dtype=jnp.float32),
        utility_intent=util_intent,
    )
    action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    rew = _directive_obedience_shaping(prev_state, next_state, directive, action, controlled_agent=0, scale=0.5)
    vals = [float(v) for v in jax.device_get(rew)]
    assert abs(vals[0] - 0.5 * _DIRECTIVE_UTILITY_THROW_REWARD) < 1e-6
    assert abs(vals[1] - 0.5 * _DIRECTIVE_UTILITY_THROW_REWARD * float(jnp.cos(jnp.deg2rad(45.0)))) < 1e-6
    assert vals[2] == 0.0
    assert abs(vals[3] - 0.5 * _DIRECTIVE_UNCOMMANDED_THROW_PENALTY) < 1e-6
    assert vals[4] == 0.0
    assert vals[5] == 0.0
