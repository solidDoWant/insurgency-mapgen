"""Tests for L0 synthetic directive obedience shaping, dry-fire/reload shaping, and directive exams."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from mapgen.sim.core.adapters import FLAT_ACTION_DIM, decode_flat_action, decode_per_agent_flat_actions
from mapgen.sim.core.adapters_actions import (
    ACTION_LAYOUT_VERSION,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_FIRE_IDX,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
)
from mapgen.sim.core.ballistics import RELOAD_NONE
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy
from mapgen.sim.core.exams import (
    _DRY_FIRE_PENALTY,
    _EMPTY_GUN_IDLE_COST,
    _NO_VIS_EXTREME_PITCH_COST,
    _NO_VIS_PITCH_LIMIT_DEG,
    CoreExamConfig,
    L0ObedienceMetrics,
    _empty_reload_and_dry_fire_shaping,
    evaluate_l0_combat_on_map,
    evaluate_l0_directive_on_map,
    evaluate_l0_obedience_exam,
    evaluate_l0_obedience_on_map,
    make_l0_combat_env_from_map_spec,
)
from mapgen.sim.core.exams_eval import _PolicyStaticMeta, _resolve_exam_ordered_utility
from mapgen.sim.core.explosives import (
    DEFAULT_C4_THROW_SPEED,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_NONE,
    ORD_SMOKE,
    PRONE_C4_THROW_SPEED,
    OrdnanceAction,
    latch_ordered_utility_kind,
    ordnance_action_mask,
    step_explosives,
)
from mapgen.sim.core.hierarchy import (
    _DIRECTIVE_UNCOMMANDED_THROW_PENALTY,
    _DIRECTIVE_UTILITY_THROW_REWARD,
    _DIRECTIVE_WRONG_UTILITY_PENALTY,
    _NO_VIS_EXTREME_PITCH_PENALTY,
    L1Directive,
    _directive_obedience_shaping,
    _directive_utility_obedience_term,
    detect_deployed_ordnance_kind,
    empty_l1_directive,
)
from mapgen.sim.core.hierarchy_directives import (
    _NO_VIS_SPIN_PENALTY,
    _NO_VIS_TRANSIT_CROUCH_PENALTY,
    _UNCOMMANDED_UTILITY_PRESS_PENALTY,
    L1_DIRECTIVE_DIM,
    L0DirectiveEnvState,
    _update_directive_cooking_fulfillment,
    sample_synthetic_l1_directives,
    wrap_level0_env_with_synthetic_directives,
)
from mapgen.sim.core.hierarchy_joint import _lower_watch_yaw_and_pitch_shaping
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    UNDERBARREL_M203_HE,
    UNDERBARREL_NONE,
    BucketCaps,
    SimConfig,
    init_empty_state,
    init_pickup_state,
)
from mapgen.sim.core.step_obs import l0_obs_dim
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
)
from mapgen.sim.rl_dist import categorical_mode, categorical_sample
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, TrainerConfig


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
        utility_kind=jnp.zeros((2, 4), dtype=jnp.int8),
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
    action = jnp.zeros((3, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, FLAT_FIRE_IDX].set(1.0)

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
    map_spec = default_training_map_spec(num_agents=4, num_rays=8)
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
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
        utility_kind=jnp.where(util_intent, jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE)),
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


def test_typed_utility_obedience_exact_wrong_uncommanded_and_once_per_directive() -> None:
    """Typed obedience rewards exact match once per directive, penalizing wrong kind (-0.08) and uncommanded (-0.05)."""
    batch_size = 5
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(11), batch_size=batch_size, caps=caps)
    teams = jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2))
    sight = jnp.zeros((batch_size, 2, 2), dtype=jnp.bool_).at[:, 0, 1].set(True)
    pickups_prev = init_pickup_state(batch_size, caps)
    gstock_prev = (
        pickups_prev.grenade_stock.at[0, 0, ORD_SMOKE]
        .set(1)
        .at[1, 0, ORD_FRAG]
        .set(1)
        .at[2, 0, ORD_FLASH]
        .set(1)
        .at[4, 0, ORD_SMOKE]
        .set(2)
    )
    gstock_next = (
        gstock_prev.at[0, 0, ORD_SMOKE]
        .set(0)
        .at[1, 0, ORD_FRAG]
        .set(0)
        .at[2, 0, ORD_FLASH]
        .set(0)
        .at[4, 0, ORD_SMOKE]
        .set(1)
    )
    weapon_prev = base.agents.weapon._replace(
        underbarrel_kind=jnp.zeros((batch_size, 2), dtype=jnp.int8).at[3, 0].set(jnp.int8(UNDERBARREL_M203_HE)),
        underbarrel_ammo=jnp.zeros((batch_size, 2), dtype=jnp.int16).at[3, 0].set(jnp.int16(2)),
    )
    weapon_next = weapon_prev._replace(
        underbarrel_ammo=weapon_prev.underbarrel_ammo.at[3, 0].set(jnp.int16(1)),
    )
    agents_prev = base.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=teams,
        pos=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        vel=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        frag_stock=jnp.zeros((batch_size, 2), dtype=jnp.int16).at[1, 0].set(1),
        weapon=weapon_prev,
    )
    agents_next = agents_prev._replace(
        frag_stock=jnp.zeros((batch_size, 2), dtype=jnp.int16),
        weapon=weapon_next,
    )
    prev_state = base._replace(
        agents=agents_prev,
        perception=base.perception._replace(sight_matrix=sight),
        pickups=pickups_prev._replace(grenade_stock=gstock_prev),
    )
    next_state = prev_state._replace(
        agents=agents_next,
        pickups=pickups_prev._replace(grenade_stock=gstock_next),
    )
    # Lane 0: ordered SMOKE, deployed SMOKE -> +0.25
    # Lane 1: ordered SMOKE, deployed FRAG -> -0.08 (wrong kind)
    # Lane 2: ordered NONE, deployed FLASH -> -0.05 (uncommanded)
    # Lane 3: ordered GL_40MM, fired M203 HE -> +0.25
    # Lane 4: ordered SMOKE, deployed SMOKE, already_fulfilled=True -> 0.0
    req_kinds = jnp.asarray([ORD_SMOKE, ORD_SMOKE, ORD_NONE, ORD_GL_40MM, ORD_SMOKE], dtype=jnp.int8)
    util_kind = jnp.zeros((batch_size, 2), dtype=jnp.int8).at[:, 0].set(req_kinds)
    directive = L1Directive(
        has_directive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        target_xy=jnp.broadcast_to(jnp.asarray([500.0, 0.0], dtype=jnp.float32), (batch_size, 2, 2)),
        watch_yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        urgency=jnp.ones((batch_size, 2), dtype=jnp.float32),
        utility_intent=util_kind > jnp.int8(ORD_NONE),
        utility_kind=util_kind,
    )
    fulfilled = jnp.asarray([False, False, False, False, True], dtype=jnp.bool_)
    action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    rew = _directive_obedience_shaping(
        prev_state,
        next_state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
        already_fulfilled=fulfilled,
    )
    vals = [float(v) for v in jax.device_get(rew)]
    assert abs(vals[0] - _DIRECTIVE_UTILITY_THROW_REWARD) < 1e-6
    assert abs(vals[1] - _DIRECTIVE_WRONG_UTILITY_PENALTY) < 1e-6
    assert abs(vals[2] - _DIRECTIVE_UNCOMMANDED_THROW_PENALTY) < 1e-6
    assert abs(vals[3] - _DIRECTIVE_UTILITY_THROW_REWARD) < 1e-6
    assert vals[4] == 0.0


def test_c4_throw_speed_and_stock_based_ordnance_mask() -> None:
    """C4 launches at 400 u/s (350 prone), and stock mask blocks uncarried items and duplicate active C4."""
    caps = BucketCaps(agents=2, areas=2, rays=0, ordnance=4)
    state = init_empty_state(jax.random.PRNGKey(21), batch_size=2, caps=caps)
    pickups = init_pickup_state(2, caps)
    pickups = pickups._replace(
        grenade_stock=pickups.grenade_stock.at[:, 0, ORD_C4].set(1).at[0, 0, ORD_SMOKE].set(1),
    )
    agents = state.agents._replace(
        alive=jnp.ones((2, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 2), dtype=jnp.bool_),
        team=jnp.full((2, 2), jnp.int8(TEAM_SECURITY), dtype=jnp.int8),
        stance=jnp.zeros((2, 2), dtype=jnp.int8).at[1, 0].set(jnp.int8(STANCE_PRONE)),
        yaw=jnp.zeros((2, 2), dtype=jnp.float32),
        pitch=jnp.zeros((2, 2), dtype=jnp.float32),
        frag_stock=jnp.zeros((2, 2), dtype=jnp.int16),
        ordnance_stock=jnp.zeros((2, 2, NUM_ORD_KINDS), dtype=jnp.int16),
    )
    # Stock mask: lane 0 carries SMOKE + C4; lane 1 carries only C4; ORD_NONE always allowed.
    mask0 = ordnance_action_mask(agents, pickups, state.world)
    assert bool(mask0[0, 0, ORD_NONE])
    assert bool(mask0[0, 0, ORD_SMOKE])
    assert bool(mask0[0, 0, ORD_C4])
    assert not bool(mask0[0, 0, ORD_FRAG])
    assert not bool(mask0[1, 0, ORD_SMOKE])

    # Masked categorical mode & sample never pick uncarried kinds even with huge logits.
    logits = jnp.full((2, NUM_ORD_KINDS), -10.0, dtype=jnp.float32).at[:, ORD_FRAG].set(50.0).at[:, ORD_C4].set(1.0)
    mode_oh = categorical_mode(logits, mask=mask0[:, 0, :])
    assert int(jnp.argmax(mode_oh[0])) == ORD_C4
    assert int(jnp.argmax(mode_oh[1])) == ORD_C4
    samp_oh, _ = categorical_sample(jax.random.PRNGKey(22), logits, mask=mask0[:, 0, :])
    assert bool(mask0[0, 0, int(jnp.argmax(samp_oh[0]))])

    # Decode C4 throw via deploy_ordered_utility (slot 12) + ordered_utility_kind=ORD_C4 -> 400 u/s (stand).
    flat = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
    decoded = decode_flat_action(
        flat,
        2,
        2,
        controlled_agent=0,
        yaw_deg=jnp.float32(0.0),
        pitch_deg=jnp.float32(0.0),
        ordered_utility_kind=jnp.full((2,), ORD_C4, dtype=jnp.int8),
    )
    assert int(decoded.ordnance.throw_kind[0, 0]) == ORD_C4
    assert abs(float(jnp.linalg.norm(decoded.ordnance.throw_vel[0, 0])) - DEFAULT_C4_THROW_SPEED) < 1e-3

    # Gating check: when directive.utility_kind == ORD_NONE, deploy_ordered_utility=1.0 produces ZERO throws!
    gated_off = decode_flat_action(
        flat,
        2,
        2,
        controlled_agent=0,
        ordered_utility_kind=jnp.full((2,), ORD_NONE, dtype=jnp.int8),
    )
    assert int(gated_off.ordnance.throw_kind[0, 0]) == ORD_NONE
    assert gated_off.ordnance.hold_cook is not None
    assert not bool(gated_off.ordnance.hold_cook[0, 0])
    # JIT parity & zero 64-bit leaves check.
    jit_decoded = jax.jit(lambda a, k: decode_flat_action(a, 2, 2, controlled_agent=0, ordered_utility_kind=k))(
        flat, jnp.full((2,), ORD_C4, dtype=jnp.int8)
    )
    assert int(jit_decoded.ordnance.throw_kind[0, 0]) == ORD_C4
    for leaf in jax.tree.leaves(jit_decoded):
        if leaf is not None:
            assert leaf.dtype not in (jnp.float64, jnp.int64, jnp.uint64)

    # Step explosives with zero throw_vel so step_explosives computes stance-aware C4 speed & decrements stock.
    map_spec = default_training_map_spec(num_agents=2, num_rays=0, enable_rays=False)
    ord_act = OrdnanceAction(
        throw_kind=jnp.zeros((2, 2), dtype=jnp.int8).at[:, 0].set(jnp.int8(ORD_C4)),
        throw_vel=jnp.zeros((2, 2, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((2, 2), dtype=jnp.bool_),
    )
    expl_out = step_explosives(
        jax.random.PRNGKey(23),
        agents,
        state.perception,
        state.world,
        ord_act,
        map_spec.tables,
        SimConfig(caps=caps, enable_explosives=True),
        pickups=pickups,
    )
    assert expl_out.pickups is not None
    assert int(expl_out.pickups.grenade_stock[0, 0, ORD_C4]) == 0
    assert int(expl_out.pickups.grenade_stock[1, 0, ORD_C4]) == 0
    # Active C4 in world blocks a second C4 in ordnance_action_mask even if agent still had C4 stock.
    still_has_c4 = pickups._replace(grenade_stock=pickups.grenade_stock.at[:, 0, ORD_C4].set(1))
    mask_with_active_c4 = ordnance_action_mask(expl_out.agents, still_has_c4, expl_out.world)
    assert not bool(mask_with_active_c4[0, 0, ORD_C4])
    # Verify standing C4 speed (~400 u/s) > prone C4 speed (~350 u/s).
    v_stand = float(jnp.linalg.norm(expl_out.world.ordnance_vel[0, 0, :2]))
    v_prone = float(jnp.linalg.norm(expl_out.world.ordnance_vel[1, 0, :2]))
    assert abs(v_stand - DEFAULT_C4_THROW_SPEED) < 5.0
    assert abs(v_prone - PRONE_C4_THROW_SPEED) < 5.0

    # Pitch-down feet-throw guard: throwing while looking straight down (-70 deg) yields 0.0 reward.
    feet_rew = _directive_utility_obedience_term(
        jnp.array([ORD_FRAG], dtype=jnp.int8),
        next_pos_xy=jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        next_yaw=jnp.array([0.0], dtype=jnp.float32),
        has_dir=jnp.array([True], dtype=jnp.bool_),
        target_xy=jnp.array([[200.0, 0.0]], dtype=jnp.float32),
        utility_kind=jnp.array([ORD_FRAG], dtype=jnp.int8),
        next_pitch=jnp.array([-70.0], dtype=jnp.float32),
    )
    assert float(feet_rew[0]) == 0.0

    # Dropping a loaded M203 on weapon swap must NOT be counted as a 40mm launch.
    prev_m203 = state._replace(
        agents=agents._replace(
            weapon=agents.weapon._replace(
                weapon_id=jnp.full((2, 2), jnp.int32(3), dtype=jnp.int32),
                underbarrel_kind=jnp.full((2, 2), jnp.int8(UNDERBARREL_M203_HE), dtype=jnp.int8),
                underbarrel_ammo=jnp.full((2, 2), jnp.int16(2), dtype=jnp.int16),
            )
        )
    )
    next_dropped = prev_m203._replace(
        agents=prev_m203.agents._replace(
            weapon=prev_m203.agents.weapon._replace(
                weapon_id=jnp.full((2, 2), jnp.int32(5), dtype=jnp.int32),
                underbarrel_kind=jnp.full((2, 2), jnp.int8(UNDERBARREL_NONE), dtype=jnp.int8),
                underbarrel_ammo=jnp.zeros((2, 2), dtype=jnp.int16),
            )
        )
    )
    assert int(detect_deployed_ordnance_kind(prev_m203, next_dropped)[0, 0]) == ORD_NONE


def test_evaluate_l0_obedience_exam_standard_and_pickup_checkpoints(tmp_path: Path) -> None:
    """Dedicated level0-obedience exam is deterministic and supports both standard and pickup-enabled L0 checkpoints."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)

    # 1) Standard directive-conditioned L0 checkpoint (no pickup inputs).
    res_std = train_level0_core(
        [map_spec],
        tmp_path / "l0_std",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            checkpoint_every=1,
            include_l1_directive=True,
            pickup_order_prob=0.0,
            seed=13,
        ),
    )
    assert res_std.checkpoint_path is not None
    pol_std = load_core_policy(res_std.checkpoint_path)
    m1 = evaluate_l0_obedience_on_map(
        map_spec,
        pol_std,
        episodes_per_map=2,
        max_ticks=30,
        directive_renew_ticks=10,
        pickup_order_prob=0.25,
        seed=42,
    )
    m2 = evaluate_l0_obedience_exam(
        res_std.checkpoint_path,
        [map_spec],
        episodes_per_map=2,
        max_ticks=30,
        directive_renew_ticks=10,
        pickup_order_prob=0.25,
        seed=42,
    )
    assert isinstance(m1, L0ObedienceMetrics)
    assert m1 == m2
    assert m1.episodes == 2
    assert m1.active_windows >= 2
    assert 0.0 <= m1.directive_move_angle_deg <= 180.0
    assert 0.0 <= m1.directive_watch_yaw_error_deg <= 180.0
    assert 0.0 <= m1.utility_exact_compliance_rate <= 1.0
    assert 0.0 <= m1.utility_wrong_kind_rate <= 1.0
    assert 0.0 <= m1.utility_uncommanded_rate <= 1.0
    assert m1.pickup_completion_rate == 0.0
    assert m1.pickup_orders == 0

    # 2) Pickup-enabled directive-conditioned L0 checkpoint.
    res_pk = train_level0_core(
        [map_spec],
        tmp_path / "l0_pk",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            checkpoint_every=1,
            include_l1_directive=True,
            pickup_order_prob=0.25,
            seed=14,
        ),
    )
    assert res_pk.checkpoint_path is not None
    m_pk = evaluate_l0_obedience_exam(
        res_pk.checkpoint_path,
        [map_spec],
        episodes_per_map=2,
        max_ticks=30,
        directive_renew_ticks=10,
        pickup_order_prob=1.0,
        seed=42,
    )
    assert m_pk.episodes == 2
    assert m_pk.pickup_orders == 2
    assert 0.0 <= m_pk.pickup_completion_rate <= 1.0
    assert 0.0 <= m_pk.directive_move_angle_deg <= 180.0
    assert 0.0 <= m_pk.directive_watch_yaw_error_deg <= 180.0


def test_in_hand_grenade_detonation_earns_zero_obedience_reward() -> None:
    """Overcooking smoke/flash/frag until in-hand detonation must earn 0.0 obedience reward, not +0.25."""
    spec = default_training_map_spec()
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(dt=0.1, caps=caps)
    key = jax.random.PRNGKey(701)

    for ord_kind, det_ticks in ((ORD_SMOKE, 61), (ORD_FLASH, 44), (ORD_FRAG, 66)):
        state = init_empty_state(key, 1, caps)
        agents0 = state.agents._replace(
            active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
            alive=jnp.ones((1, 2), dtype=jnp.bool_),
            health=jnp.full((1, 2), 100.0, dtype=jnp.float32),
            team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
            pos=jnp.asarray([[[0.0, 0.0, 0.0], [4000.0, 0.0, 0.0]]], dtype=jnp.float32),
            yaw=jnp.zeros((1, 2), dtype=jnp.float32),
            pitch=jnp.zeros((1, 2), dtype=jnp.float32),
            frag_stock=jnp.full((1, 2), 2, dtype=jnp.int16),
            ordnance_stock=state.agents.ordnance_stock.at[:, :, ord_kind].set(2),
        )
        cur_state = state._replace(agents=agents0)
        hold_act = OrdnanceAction(
            throw_kind=jnp.asarray([[ord_kind, ORD_NONE]], dtype=jnp.int8),
            throw_vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((1, 2), dtype=jnp.bool_),
            hold_cook=jnp.asarray([[True, False]], dtype=jnp.bool_),
            throw_underhand=jnp.zeros((1, 2), dtype=jnp.bool_),
        )
        for _ in range(det_ticks - 1):
            out = step_explosives(
                key, cur_state.agents, cur_state.perception, cur_state.world, hold_act, spec.tables, config
            )
            cur_state = cur_state._replace(agents=out.agents, perception=out.perception, world=out.world)
        assert int(cur_state.agents.cooking_kind[0, 0]) == ord_kind

        # Detonation tick in hand.
        out_boom = step_explosives(
            key, cur_state.agents, cur_state.perception, cur_state.world, hold_act, spec.tables, config
        )
        next_state = cur_state._replace(agents=out_boom.agents, perception=out_boom.perception, world=out_boom.world)
        assert int(next_state.agents.cooking_kind[0, 0]) == ORD_NONE
        detected = detect_deployed_ordnance_kind(cur_state, next_state)
        assert int(detected[0, 0]) == ORD_NONE

        rew = _directive_utility_obedience_term(
            detected[:, 0],
            next_pos_xy=next_state.agents.pos[:, 0, :2],
            next_yaw=next_state.agents.yaw[:, 0],
            next_pitch=next_state.agents.pitch[:, 0],
            has_dir=jnp.ones((1,), dtype=jnp.bool_),
            target_xy=jnp.asarray([[500.0, 0.0]], dtype=jnp.float32),
            utility_kind=jnp.asarray([ord_kind], dtype=jnp.int8),
        )
        assert float(rew[0]) == 0.0


def test_l1_utility_order_latched_mid_cook_releases_and_credits_original_kind() -> None:
    """If L1 withdraws or changes ordered_utility_kind at tick 6 mid-cook, L0 still releases & gets credited."""
    spec = default_training_map_spec()
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(dt=0.1, caps=caps)
    key = jax.random.PRNGKey(702)

    for updated_kind in (ORD_NONE, ORD_SMOKE):
        state = init_empty_state(key, 1, caps)
        agents0 = state.agents._replace(
            active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
            alive=jnp.ones((1, 2), dtype=jnp.bool_),
            health=jnp.full((1, 2), 100.0, dtype=jnp.float32),
            team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
            pos=jnp.asarray([[[0.0, 0.0, 0.0], [4000.0, 0.0, 0.0]]], dtype=jnp.float32),
            yaw=jnp.zeros((1, 2), dtype=jnp.float32),
            pitch=jnp.zeros((1, 2), dtype=jnp.float32),
            frag_stock=jnp.full((1, 2), 2, dtype=jnp.int16),
            ordnance_stock=state.agents.ordnance_stock.at[:, :, ORD_FRAG].set(2).at[:, :, ORD_SMOKE].set(2),
        )
        cur_state = state._replace(agents=agents0)
        flat_hold = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
        flat_release = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, FLAT_DEPLOY_UTILITY_IDX].set(-1.0)

        # Ticks 0..5: L1 orders ORD_FRAG; Ticks 6..31: L1 withdraws/changes order while L0 keeps holding.
        for t in range(32):
            ord_k = ORD_FRAG if t < 6 else updated_kind
            latched_k = latch_ordered_utility_kind(
                jnp.asarray([ord_k], dtype=jnp.int8), cur_state.agents.cooking_kind[:, 0]
            )
            sim_act = decode_flat_action(
                flat_hold,
                batch_size=1,
                num_agents=2,
                controlled_agent=0,
                ordered_utility_kind=latched_k,
            )
            out = step_explosives(
                key, cur_state.agents, cur_state.perception, cur_state.world, sim_act.ordnance, spec.tables, config
            )
            cur_state = cur_state._replace(agents=out.agents, perception=out.perception, world=out.world)
            assert int(cur_state.agents.cooking_kind[0, 0]) == ORD_FRAG
            assert not bool(cur_state.world.ordnance_active[0, 0])

        # Tick 32: L0 releases -> spawns ORD_FRAG cleanly despite L1's updated_kind!
        latched_rel = latch_ordered_utility_kind(
            jnp.asarray([updated_kind], dtype=jnp.int8), cur_state.agents.cooking_kind[:, 0]
        )
        rel_act = decode_flat_action(
            flat_release,
            batch_size=1,
            num_agents=2,
            controlled_agent=0,
            ordered_utility_kind=latched_rel,
        )
        out_rel = step_explosives(
            key, cur_state.agents, cur_state.perception, cur_state.world, rel_act.ordnance, spec.tables, config
        )
        next_state = cur_state._replace(agents=out_rel.agents, perception=out_rel.perception, world=out_rel.world)
        assert bool(next_state.world.ordnance_active[0, 0]) is True
        assert int(next_state.world.ordnance_kind[0, 0]) == ORD_FRAG

        # Obedience shaping credits the latched ORD_FRAG order (+0.25) instead of penalizing (-0.05 / -0.08)!
        updated_dir = L1Directive(
            has_directive=jnp.asarray([[updated_kind != ORD_NONE, False]], dtype=jnp.bool_),
            target_xy=jnp.asarray([[[500.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32),
            watch_yaw=jnp.zeros((1, 2), dtype=jnp.float32),
            urgency=jnp.zeros((1, 2), dtype=jnp.float32),
            utility_intent=jnp.asarray([[updated_kind != ORD_NONE, False]], dtype=jnp.bool_),
            utility_kind=jnp.asarray([[updated_kind, ORD_NONE]], dtype=jnp.int8),
        )
        shaping = _directive_obedience_shaping(
            cur_state,
            next_state,
            updated_dir,
            flat_release,
            controlled_agent=0,
            scale=1.0,
        )
        assert float(shaping[0]) >= float(_DIRECTIVE_UTILITY_THROW_REWARD) - 1e-4


def test_directive_cooking_fulfillment_no_double_reward_and_no_stale_credit() -> None:
    """Second grenade under fulfilled order does not double-pay; prior-order throw does not consume new order."""
    caps = BucketCaps(agents=2, rays=0)
    key = jax.random.PRNGKey(705)
    sim0 = init_empty_state(key, 1, caps)
    cooking_sim = sim0._replace(
        agents=sim0.agents._replace(cooking_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8))
    )
    released_sim = sim0._replace(agents=sim0.agents._replace(cooking_kind=jnp.zeros((1, 2), dtype=jnp.int8)))
    new_dir = L1Directive(
        has_directive=jnp.asarray([[True, False]], dtype=jnp.bool_),
        target_xy=jnp.zeros((1, 2, 2), dtype=jnp.float32),
        watch_yaw=jnp.zeros((1, 2), dtype=jnp.float32),
        urgency=jnp.zeros((1, 2), dtype=jnp.float32),
        utility_intent=jnp.asarray([[True, False]], dtype=jnp.bool_),
        utility_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
    )
    deployed_frag = jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8)

    # Case A: second frag started under an already-fulfilled order, then order renewed (utility_fulfilled=False).
    st_ineligible = L0DirectiveEnvState(
        sim_state=cooking_sim,
        directive=new_dir,
        utility_fulfilled=jnp.zeros((1, 2), dtype=jnp.bool_),
        cooking_order_eligible=jnp.zeros((1, 2), dtype=jnp.bool_),
        cooking_from_current_order=jnp.zeros((1, 2), dtype=jnp.bool_),
    )
    eff_ful_a, next_ful_a, _, _ = _update_directive_cooking_fulfillment(
        st_ineligible, released_sim, deployed_frag, controlled_agent=0
    )
    assert bool(eff_ful_a[0]) is True  # blocked from double-reward!
    assert bool(next_ful_a[0, 0]) is False  # does NOT consume new order's utility_fulfilled!

    # Case B: frag started under an unfulfilled prior order, then renewed to a new frag order before release.
    st_prior = L0DirectiveEnvState(
        sim_state=cooking_sim,
        directive=new_dir,
        utility_fulfilled=jnp.zeros((1, 2), dtype=jnp.bool_),
        cooking_order_eligible=jnp.asarray([[True, False]], dtype=jnp.bool_),
        cooking_from_current_order=jnp.zeros((1, 2), dtype=jnp.bool_),
    )
    eff_ful_b, next_ful_b, _, _ = _update_directive_cooking_fulfillment(
        st_prior, released_sim, deployed_frag, controlled_agent=0
    )
    assert bool(eff_ful_b[0]) is False  # eligible for obedience reward for its prior order!
    assert bool(next_ful_b[0, 0]) is False  # does NOT consume the brand-new order's utility_fulfilled!


def test_no_vis_spin_and_transit_crouch_penalties_zero_in_combat() -> None:
    """Spin and transit-crouch penalties fire only when no enemy is visible and are 0.0 in combat."""
    # 7 lanes:
    # 0: no vis, no spin (yaw 0->0), standing, transit (dist=300u) -> 0.0
    # 1: no vis, full spin (yaw 0->15 deg), standing, no directive -> -_NO_VIS_SPIN_PENALTY
    # 2: no vis, half spin (yaw 0->7.5 deg), standing, no directive -> -0.25 * _NO_VIS_SPIN_PENALTY
    # 3: enemy vis, full spin (yaw 0->15 deg), crouch, transit (dist=300u) -> 0.0 (combat is free!)
    # 4: no vis, no spin, crouch, transit (dist=300u) -> -_NO_VIS_TRANSIT_CROUCH_PENALTY
    # 5: no vis, no spin, prone, transit (dist=300u) -> -_NO_VIS_TRANSIT_CROUCH_PENALTY
    # 6: no vis, no spin, crouch, holding close (dist=100u <= 150u) -> 0.0
    batch_size = 7
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(808), batch_size=batch_size, caps=caps)
    teams = jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2))
    sight = jnp.zeros((batch_size, 2, 2), dtype=jnp.bool_).at[3, 0, 1].set(True)

    prev_ag = base.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=teams,
        pos=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        vel=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        stance=jnp.full((batch_size, 2), jnp.int8(STANCE_STAND), dtype=jnp.int8),
    )
    next_yaws = jnp.asarray([0.0, 15.0, 7.5, 15.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    next_stances = jnp.asarray(
        [
            STANCE_STAND,
            STANCE_STAND,
            STANCE_STAND,
            STANCE_CROUCH,
            STANCE_CROUCH,
            STANCE_PRONE,
            STANCE_CROUCH,
        ],
        dtype=jnp.int8,
    )
    next_ag = prev_ag._replace(
        yaw=prev_ag.yaw.at[:, 0].set(next_yaws),
        stance=prev_ag.stance.at[:, 0].set(next_stances),
    )
    prev_state = base._replace(agents=prev_ag, perception=base.perception._replace(sight_matrix=sight))
    next_state = base._replace(agents=next_ag, perception=base.perception._replace(sight_matrix=sight))

    has_dir = (
        jnp.zeros((batch_size, 2), dtype=jnp.bool_)
        .at[:, 0]
        .set(jnp.asarray([True, False, False, True, True, True, True], dtype=jnp.bool_))
    )
    target_x = jnp.asarray([300.0, 0.0, 0.0, 300.0, 300.0, 300.0, 100.0], dtype=jnp.float32)
    target_xy = jnp.zeros((batch_size, 2, 2), dtype=jnp.float32).at[:, 0, 0].set(target_x)
    # Set watch_yaw=90 deg so cos(0 - 90) == 0.0, isolating spin & transit-crouch penalties cleanly.
    directive = L1Directive(
        has_directive=has_dir,
        target_xy=target_xy,
        watch_yaw=jnp.full((batch_size, 2), jnp.float32(90.0), dtype=jnp.float32),
        urgency=jnp.ones((batch_size, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((batch_size, 2), dtype=jnp.bool_),
        utility_kind=jnp.zeros((batch_size, 2), dtype=jnp.int8),
    )
    action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    rew = _directive_obedience_shaping(prev_state, next_state, directive, action, controlled_agent=0, scale=1.0)
    vals = [float(v) for v in jax.device_get(rew)]
    assert abs(vals[0]) < 1e-6
    assert abs(vals[1] - (-_NO_VIS_SPIN_PENALTY)) < 1e-6
    assert abs(vals[2] - (-0.25 * _NO_VIS_SPIN_PENALTY)) < 1e-6
    assert abs(vals[3]) < 1e-6
    assert abs(vals[4] - (-_NO_VIS_TRANSIT_CROUCH_PENALTY)) < 1e-6
    assert abs(vals[5] - (-_NO_VIS_TRANSIT_CROUCH_PENALTY)) < 1e-6
    assert abs(vals[6]) < 1e-6

    # Verify the same motor-contract penalties in joint L0 shaping (_lower_watch_yaw_and_pitch_shaping).
    joint_rew, _ = _lower_watch_yaw_and_pitch_shaping(
        prev_state,
        next_state,
        directive,
        watch_yaw_reward=0.0,
        move_speed_reward=0.0,
        controlled_agent=0,
    )
    jvals = [float(v) for v in jax.device_get(joint_rew)]
    assert abs(jvals[0]) < 1e-6
    assert abs(jvals[1] - (-_NO_VIS_SPIN_PENALTY)) < 1e-6
    assert abs(jvals[2] - (-0.25 * _NO_VIS_SPIN_PENALTY)) < 1e-6
    assert abs(jvals[3]) < 1e-6
    assert abs(jvals[4] - (-_NO_VIS_TRANSIT_CROUCH_PENALTY)) < 1e-6
    assert abs(jvals[5] - (-_NO_VIS_TRANSIT_CROUCH_PENALTY)) < 1e-6
    assert abs(jvals[6]) < 1e-6


def test_synth_directives_out_of_stock_safe_dist_and_local_radius() -> None:
    """Synthetic directives never order uncarried items, guard close-range lethal throws, and respect local_radius_u."""
    map_spec = default_training_map_spec(num_agents=2, num_rays=0, enable_rays=False)
    caps = map_spec.config.caps
    batch_size = 16
    state = init_empty_state(jax.random.PRNGKey(901), batch_size=batch_size, caps=caps)
    agents_empty = state.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        pos=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        frag_stock=jnp.zeros((batch_size, 2), dtype=jnp.int16),
        ordnance_stock=jnp.zeros((batch_size, 2, NUM_ORD_KINDS), dtype=jnp.int16),
        weapon=state.agents.weapon._replace(
            underbarrel_kind=jnp.zeros((batch_size, 2), dtype=jnp.int8),
            underbarrel_ammo=jnp.zeros((batch_size, 2), dtype=jnp.int16),
        ),
    )
    st_empty = state._replace(agents=agents_empty, pickups=None)

    # 1) Out-of-stock agent must NEVER receive a utility order (even with utility_order_prob_scale=10.0).
    d_empty = sample_synthetic_l1_directives(
        jax.random.PRNGKey(902), st_empty, map_spec.tables, utility_order_prob_scale=10.0
    )
    assert bool(jnp.all(d_empty.utility_kind == jnp.int8(ORD_NONE)))
    assert bool(jnp.all(~d_empty.utility_intent))

    # 2) Close-range (< 250u) lethal guard: with local_radius_u=120.0 (max dist < 250u), frag-only agent gets ORD_NONE,
    #    while smoke-carrying agent still gets ORD_SMOKE.
    st_frag_only = st_empty._replace(
        agents=agents_empty._replace(
            frag_stock=jnp.ones((batch_size, 2), dtype=jnp.int16),
            ordnance_stock=agents_empty.ordnance_stock.at[:, :, ORD_FRAG].set(1),
        )
    )
    d_close_frag = sample_synthetic_l1_directives(
        jax.random.PRNGKey(903),
        st_frag_only,
        map_spec.tables,
        utility_order_prob_scale=10.0,
        local_radius_u=120.0,
    )
    assert bool(jnp.all(d_close_frag.utility_kind == jnp.int8(ORD_NONE)))

    st_smoke_only = st_empty._replace(
        agents=agents_empty._replace(
            ordnance_stock=agents_empty.ordnance_stock.at[:, :, ORD_SMOKE].set(1),
        )
    )
    d_close_smoke = sample_synthetic_l1_directives(
        jax.random.PRNGKey(904),
        st_smoke_only,
        map_spec.tables,
        utility_order_prob_scale=10.0,
        local_radius_u=120.0,
    )
    assert bool(jnp.all(d_close_smoke.utility_kind == jnp.int8(ORD_SMOKE)))

    # 3) Local radius sampling clamps targets near agent instead of map-wide distant areas.
    far_centers = jnp.asarray(
        [[200.0, 0.0, 0.0], [0.0, 250.0, 0.0], [2000.0, 2000.0, 0.0], [-2000.0, 1500.0, 0.0]],
        dtype=jnp.float32,
    )
    local_tables = map_spec.tables._replace(area_centers=far_centers, num_areas=jnp.int32(4))
    d_local = sample_synthetic_l1_directives(
        jax.random.PRNGKey(905),
        st_empty,
        local_tables,
        local_radius_u=300.0,
    )
    dists = jnp.hypot(d_local.target_xy[..., 0], d_local.target_xy[..., 1])
    # Random offset box [-300, 300]^2 has max diagonal 300 * sqrt(2) ~= 424.3u, far below 2000u.
    assert float(jnp.max(dists)) <= 300.0 * 1.42


def test_immediate_ordered_utility_throws_without_self_kill_and_masks_obs() -> None:
    """immediate_ordered_utility=True throws cleanly on tick 0 without self-kill and masks obs once fulfilled."""
    spec = default_training_map_spec(num_agents=2, num_rays=8, enable_rays=True)
    flat_deploy = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
    ord_k = jnp.asarray([ORD_FRAG], dtype=jnp.int8)

    # 1) decode_flat_action & decode_per_agent_flat_actions with immediate_ordered_utility=True.
    imm_single = decode_flat_action(
        flat_deploy, 1, 2, controlled_agent=0, ordered_utility_kind=ord_k, immediate_ordered_utility=True
    )
    assert imm_single.ordnance.hold_cook is not None
    assert not bool(imm_single.ordnance.hold_cook[0, 0])
    assert imm_single.ordnance.immediate_throw is not None
    assert bool(imm_single.ordnance.immediate_throw[0, 0])
    assert int(imm_single.ordnance.throw_kind[0, 0]) == ORD_FRAG

    imm_multi = decode_per_agent_flat_actions(
        flat_deploy[:, None, :].repeat(2, axis=1),
        ordered_utility_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
        immediate_ordered_utility=True,
    )
    assert imm_multi.ordnance.hold_cook is not None
    assert not bool(imm_multi.ordnance.hold_cook[0, 0])
    assert imm_multi.ordnance.immediate_throw is not None
    assert bool(imm_multi.ordnance.immediate_throw[0, 0])

    # 2) Wrapped L0 combat env with immediate_ordered_utility=True:
    #    - tick 0 throws immediately (no cooking_kind, throw_busy_timer > 0)
    #    - obs directive utility one-hot immediately masks to all zeros once utility_fulfilled == True
    #    - holding action[12]=1.0 on subsequent ticks does NOT throw a second grenade or cause self-kill.
    base_spec, base_reset, base_step = make_l0_combat_env_from_map_spec(
        spec,
        batch_size=1,
        max_ticks=80,
        auto_reset=False,
        immediate_ordered_utility=True,
    )
    _, reset_fn, step_fn = wrap_level0_env_with_synthetic_directives(
        base_spec,
        base_reset,
        base_step,
        controlled_agent=0,
        auto_reset=False,
        directive_renew_ticks=0,
    )
    state, _obs0 = reset_fn(jax.random.PRNGKey(910), spec.tables)
    # Force an active ORD_FRAG directive and 2 frags in stock, with target 400u ahead along yaw=0.
    ag0 = state.sim_state.agents._replace(
        yaw=jnp.zeros_like(state.sim_state.agents.yaw),
        pitch=jnp.zeros_like(state.sim_state.agents.pitch),
        frag_stock=jnp.full_like(state.sim_state.agents.frag_stock, 2),
        ordnance_stock=state.sim_state.agents.ordnance_stock.at[:, 0, ORD_FRAG].set(2),
    )
    dir0 = L1Directive(
        has_directive=jnp.ones((1, 2), dtype=jnp.bool_),
        target_xy=ag0.pos[..., :2] + jnp.asarray([[[400.0, 0.0], [400.0, 0.0]]], dtype=jnp.float32),
        watch_yaw=jnp.zeros((1, 2), dtype=jnp.float32),
        urgency=jnp.ones((1, 2), dtype=jnp.float32),
        utility_intent=jnp.asarray([[True, False]], dtype=jnp.bool_),
        utility_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
    )
    state = state._replace(sim_state=state.sim_state._replace(agents=ag0), directive=dir0)

    next_state, out1 = step_fn(jax.random.PRNGKey(911), state, flat_deploy, spec.tables)
    assert bool(next_state.utility_fulfilled[0, 0]) is True
    assert int(next_state.sim_state.agents.cooking_kind[0, 0]) == ORD_NONE
    assert float(next_state.sim_state.agents.throw_busy_timer[0, 0]) > 0.0
    assert int(next_state.sim_state.agents.frag_stock[0, 0]) == 1
    # Trailing 8 dims of obs are the utility_kind one-hot (ORD_FRAG..ORD_GL_40MM_SMOKE): must be all 0.0 once fulfilled!
    util_oh_after = out1.obs[0, -(NUM_ORD_KINDS - 1) :]
    assert float(jnp.max(jnp.abs(util_oh_after))) == 0.0


def test_watch_yaw_spin_gating_custom_rewards_and_no_vis_crouch_penalty() -> None:
    """Spin penalty gates off above free_err_deg; custom rewards and no-vis crouch penalty scale cleanly."""
    batch_size = 4
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(920), batch_size=batch_size, caps=caps)
    teams = jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2))
    sight = jnp.zeros((batch_size, 2, 2), dtype=jnp.bool_)

    # Lanes:
    # 0: has_dir=True, watch_yaw=90, prev_yaw=0 (err=90 > 20 -> spin FREE!), next_yaw=15 -> look_rew only
    # 1: has_dir=True, watch_yaw=10, prev_yaw=0 (err=10 <= 20 -> spin PENALIZED!), next_yaw=15 -> look_rew - spin_pen
    # 2: has_dir=False (Pass 1!), crouching out of combat -> -no_vis_crouch_penalty
    # 3: has_dir=True, standing, enemy vis, threw ordered frag -> +custom utility_throw_reward
    sight = sight.at[3, 0, 1].set(True)
    prev_ag = base.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=teams,
        pos=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        vel=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        stance=jnp.full((batch_size, 2), jnp.int8(STANCE_STAND), dtype=jnp.int8),
        frag_stock=jnp.full((batch_size, 2), jnp.int16(1), dtype=jnp.int16),
    )
    next_ag = prev_ag._replace(
        yaw=prev_ag.yaw.at[0, 0].set(15.0).at[1, 0].set(15.0),
        stance=prev_ag.stance.at[2, 0].set(jnp.int8(STANCE_CROUCH)),
        frag_stock=prev_ag.frag_stock.at[3, 0].set(jnp.int16(0)),
    )
    prev_state = base._replace(agents=prev_ag, perception=base.perception._replace(sight_matrix=sight))
    next_state = base._replace(agents=next_ag, perception=base.perception._replace(sight_matrix=sight))
    directive = L1Directive(
        has_directive=jnp.zeros((batch_size, 2), dtype=jnp.bool_)
        .at[:, 0]
        .set(jnp.asarray([True, True, False, True], dtype=jnp.bool_)),
        target_xy=jnp.broadcast_to(jnp.asarray([500.0, 0.0], dtype=jnp.float32), (batch_size, 2, 2)),
        watch_yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32).at[0, 0].set(90.0).at[1, 0].set(10.0),
        urgency=jnp.ones((batch_size, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((batch_size, 2), dtype=jnp.bool_).at[3, 0].set(True),
        utility_kind=jnp.zeros((batch_size, 2), dtype=jnp.int8).at[3, 0].set(jnp.int8(ORD_FRAG)),
    )
    action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    rew = _directive_obedience_shaping(
        prev_state,
        next_state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
        no_vis_spin_penalty=0.004,
        no_vis_spin_penalty_free_err_deg=20.0,
        no_vis_crouch_penalty=0.005,
        directive_utility_throw_reward=1.25,
        directive_look_align_reward=0.012,
    )
    vals = [float(v) for v in jax.device_get(rew)]
    # Lane 0: spin is free (90 > 20), only look_rew = 0.012 * cos(75 deg)
    expected_0 = 0.012 * float(jnp.cos(jnp.deg2rad(75.0)))
    assert abs(vals[0] - expected_0) < 1e-6
    # Lane 1: spin is penalized (10 <= 20), look_rew = 0.012 * cos(5 deg) - 0.004
    expected_1 = 0.012 * float(jnp.cos(jnp.deg2rad(5.0))) - 0.004
    assert abs(vals[1] - expected_1) < 1e-6
    # Lane 2: Pass 1 (has_dir=False) crouching out of combat -> -0.005
    assert abs(vals[2] - (-0.005)) < 1e-6
    # Lane 3: Custom utility_throw_reward = +1.25
    assert abs(vals[3] - 1.25) < 1e-6


def test_directive_obedience_shaping_penalizes_uncommanded_utility_press() -> None:
    """Pressing action[12] > 0 without an active unfulfilled utility order incurs -0.02 unless cooking."""
    batch_size = 6
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(930), batch_size=batch_size, caps=caps)
    teams = jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2))
    # Mark enemy visible so look_rew / pitch_pen / spin_pen are 0.0, isolating util_press_pen.
    sight = jnp.zeros((batch_size, 2, 2), dtype=jnp.bool_).at[:, 0, 1].set(True)
    # Lanes:
    # 0: has_dir=True, utility_kind=ORD_NONE, fulfilled=False, cooking=NONE, act[12]=+1 -> -0.02
    # 1: has_dir=False, utility_kind=ORD_NONE, fulfilled=False, cooking=NONE, act[12]=+1 -> -0.02
    # 2: has_dir=True, utility_kind=ORD_FRAG, fulfilled=False, cooking=NONE, act[12]=+1 -> 0.0 (ordered)
    # 3: has_dir=True, utility_kind=ORD_FRAG, fulfilled=True, cooking=NONE, act[12]=+1 -> -0.02 (already fulfilled)
    # 4: has_dir=True, utility_kind=ORD_NONE, fulfilled=True, cooking=FRAG, act[12]=+1 -> 0.0 (cooking latch)
    # 5: has_dir=True, utility_kind=ORD_NONE, fulfilled=False, cooking=NONE, act[12]=-1 -> 0.0 (not pressed)
    cooking_kind = jnp.zeros((batch_size, 2), dtype=jnp.int8).at[4, 0].set(jnp.int8(ORD_FRAG))
    ag = base.agents._replace(
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=teams,
        pos=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        vel=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
        yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        cooking_kind=cooking_kind,
    )
    state = base._replace(agents=ag, perception=base.perception._replace(sight_matrix=sight))
    has_dir = (
        jnp.zeros((batch_size, 2), dtype=jnp.bool_)
        .at[:, 0]
        .set(jnp.asarray([True, False, True, True, True, True], dtype=jnp.bool_))
    )
    util_kind = (
        jnp.zeros((batch_size, 2), dtype=jnp.int8)
        .at[:, 0]
        .set(jnp.asarray([ORD_NONE, ORD_NONE, ORD_FRAG, ORD_FRAG, ORD_NONE, ORD_NONE], dtype=jnp.int8))
    )
    directive = L1Directive(
        has_directive=has_dir,
        target_xy=jnp.broadcast_to(jnp.asarray([500.0, 0.0], dtype=jnp.float32), (batch_size, 2, 2)),
        watch_yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        urgency=jnp.ones((batch_size, 2), dtype=jnp.float32),
        utility_intent=util_kind > jnp.int8(ORD_NONE),
        utility_kind=util_kind,
    )
    fulfilled = jnp.asarray([False, False, False, True, True, False], dtype=jnp.bool_)
    action = (
        jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
        .at[:, FLAT_DEPLOY_UTILITY_IDX]
        .set(jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.0, -1.0], dtype=jnp.float32))
    )

    rew_default = _directive_obedience_shaping(
        state,
        state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
        already_fulfilled=fulfilled,
    )
    assert all(abs(float(v)) < 1e-6 for v in jax.device_get(rew_default))
    assert _UNCOMMANDED_UTILITY_PRESS_PENALTY == 0.0

    pen = 0.02
    rew = _directive_obedience_shaping(
        state,
        state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
        already_fulfilled=fulfilled,
        uncommanded_utility_press_penalty=pen,
    )
    vals = [float(v) for v in jax.device_get(rew)]
    assert abs(vals[0] - (-pen)) < 1e-6
    assert abs(vals[1] - (-pen)) < 1e-6
    assert abs(vals[2]) < 1e-6
    assert abs(vals[3] - (-pen)) < 1e-6
    assert abs(vals[4]) < 1e-6
    assert abs(vals[5]) < 1e-6


def test_l0_exams_gate_uncommanded_utility_deploy_for_directive_policies() -> None:
    """Directive-conditioned L0 exams pass ordered_utility_kind=ORD_NONE so action[12]>0 does not throw frags."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8)
    caps = map_spec.config.caps
    dir_obs_dim = l0_obs_dim(caps) + L1_DIRECTIVE_DIM
    params = RecurrentActorCritic(
        TrainerConfig(hidden_dim=8),
        obs_dim=dir_obs_dim,
        action_dim=FLAT_ACTION_DIM,
        is_discrete=False,
        obs_shape=(dir_obs_dim,),
        action_shape=(FLAT_ACTION_DIM,),
        action_dtype=jnp.float32,
    ).init_params(jax.random.PRNGKey(940))
    # Force action[12] (deploy_ordered_utility) strongly positive unconditionally.
    params = params._replace(
        pi_w=jnp.zeros_like(params.pi_w),
        pi_b=jnp.zeros_like(params.pi_b).at[FLAT_DEPLOY_UTILITY_IDX].set(jnp.float32(10.0)),
    )
    policy = LoadedCorePolicy(
        params=params,
        obs_norm=init_running_stats((dir_obs_dim,)),
        popart_state=init_popart(),
        meta={
            "obs_dim": dir_obs_dim,
            "action_dim": FLAT_ACTION_DIM,
            "level": "level0",
            "action_layout_version": ACTION_LAYOUT_VERSION,
            "config": {"use_obs_norm": False, "action_dist": "tanh_gaussian"},
        },
        act_fn=lambda *_args, **_kwargs: (jnp.zeros((1,)), jnp.zeros((1,)), jnp.zeros((1,))),
    )

    # 8v8/4v4 directive exam (full-team and single-agent): must NOT throw uncommanded frags.
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=12, seed=11)
    dir_full = evaluate_l0_directive_on_map(map_spec, policy, cfg=cfg, control_full_team=True)
    dir_single = evaluate_l0_directive_on_map(map_spec, policy, cfg=cfg, control_full_team=False)
    assert dir_full.frags_thrown_per_episode == 0.0
    assert dir_single.frags_thrown_per_episode == 0.0

    # Unit-check _resolve_exam_ordered_utility gating for directive vs non-directive and legacy v2 policies.
    dummy_dir = empty_l1_directive(2, caps.agents)
    cooking = jnp.zeros((2, caps.agents), dtype=jnp.int8)
    dir_meta = _PolicyStaticMeta(
        obs_dim=dir_obs_dim,
        action_dim=FLAT_ACTION_DIM,
        hidden_dim=8,
        use_obs_norm=False,
        obs_clip=10.0,
        action_dist="tanh_gaussian",
        level="level0",
        decision_stride=1,
        action_layout_version=ACTION_LAYOUT_VERSION,
    )
    ord_dir, det_dir = _resolve_exam_ordered_utility(
        has_dir=False,
        fixed_objective_directive=False,
        policy_meta=dir_meta,
        act_ver=ACTION_LAYOUT_VERSION,
        next_dir=dummy_dir,
        cooking_kind=cooking,
        caps=caps,
    )
    assert ord_dir is not None
    assert det_dir is None
    assert bool(jnp.all(ord_dir == jnp.int8(ORD_NONE)))

    plain_meta = _PolicyStaticMeta(
        obs_dim=l0_obs_dim(caps),
        action_dim=FLAT_ACTION_DIM,
        hidden_dim=8,
        use_obs_norm=False,
        obs_clip=10.0,
        action_dist="tanh_gaussian",
        level="level0",
        decision_stride=1,
        action_layout_version=ACTION_LAYOUT_VERSION,
    )
    ord_plain, det_plain = _resolve_exam_ordered_utility(
        has_dir=False,
        fixed_objective_directive=False,
        policy_meta=plain_meta,
        act_ver=ACTION_LAYOUT_VERSION,
        next_dir=dummy_dir,
        cooking_kind=cooking,
        caps=caps,
    )
    assert ord_plain is None
    assert det_plain is None

    ord_v2, det_v2 = _resolve_exam_ordered_utility(
        has_dir=False,
        fixed_objective_directive=True,
        policy_meta=dir_meta,
        act_ver=LEGACY_V2_ACTION_LAYOUT_VERSION,
        next_dir=dummy_dir,
        cooking_kind=cooking,
        caps=caps,
    )
    assert ord_v2 is None
    assert det_v2 is None

    # 1v1 combat exam with directive-conditioned L0 runs cleanly with gated utility.
    combat_m = evaluate_l0_combat_on_map(map_spec, policy, cfg=cfg, max_ticks=12)
    assert combat_m.episodes == 2
