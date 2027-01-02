"""Tests for ego-relative observation layout v4 and 16-channel flat actions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    FLAT_ACTION_DIM,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_FIRE_IDX,
    FLAT_SIDERAIL_IDX,
    FLAT_STANCE_SLICE,
    FLAT_WEAPON_SLOT_SLICE,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    LEGACY_V4_ACTION_LAYOUT_VERSION,
    decode_flat_action,
    decode_flat_action_for_layout,
    decode_per_agent_flat_actions,
    decode_per_agent_flat_actions_for_layout,
    make_level0_env,
)
from mapgen.sim.core.ballistics import (
    RELOAD_DRY,
    RELOAD_NONE,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.exams_l0 import _DRY_FIRE_PENALTY, _EMPTY_GUN_IDLE_COST, _empty_reload_and_dry_fire_shaping
from mapgen.sim.core.explosives import DEFAULT_THROW_BUSY_SECONDS
from mapgen.sim.core.movement import CRAWL_LOWER_SECONDS
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
    init_gear_state,
)
from mapgen.sim.core.step import (
    BASE_OBS_DIM,
    COOKING_OBS_DIM,
    ENEMY_LIGHT_SPOT_DIM,
    L1_C4_ACTIVE_OBS_DIM,
    MACRO_OBS_DIM,
    OBS_FRAG_STOCK_IDX,
    OBS_LAYOUT_VERSION,
    OBS_THROW_BUSY_IDX,
    ORDNANCE_STOCK_OBS_DIM,
    TACTICAL_OBS_DIM,
    TEAMMATE_OBS_DIM,
    WEAPON_OBS_DIM,
    build_obs,
    idle_sim_action,
    l0_obs_dim,
    obs_dim,
    sim_step,
)
from mapgen.sim.core.step_obs import OBS_WEAPON_SLOT_IDX, agent_enemy_weapon_props, v8_obs_to_v7_obs
from mapgen.sim.core.train_runner import default_flat_action_init_bias
from mapgen.sim.map import MAX_RANGE


def _make_tables(
    caps: BucketCaps,
    *,
    objective_zones: jax.Array | None = None,
    can_reload_crawl: tuple[bool, ...] | None = None,
) -> SimStaticTables:
    """Build minimal open-space static tables for observation and action tests."""
    wt = default_ballistics_tables()
    if can_reload_crawl is not None:
        n = len(can_reload_crawl)
        wt = jax.tree.map(
            lambda x: jnp.repeat(x, n, axis=0) if isinstance(x, jax.Array) and x.shape[:1] == (1,) else x,
            wt,
        )
        wt = wt._replace(can_reload_crawl=jnp.asarray(can_reload_crawl, dtype=jnp.bool_))
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.tile(jnp.asarray([-2000.0, -2000.0, 2000.0, 2000.0], dtype=jnp.float32), (caps.areas, 1)),
        area_heights=jnp.tile(jnp.asarray([0.0, 128.0], dtype=jnp.float32), (caps.areas, 1)),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.zeros((caps.areas, caps.areas), dtype=jnp.int32),
        walk_dist=jnp.zeros((caps.areas, caps.areas), dtype=jnp.float32),
        num_areas=jnp.int32(1),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.ones((caps.areas, caps.areas), dtype=jnp.bool_),
        objective_zones=objective_zones,
        weapon_tables=wt,
    )


def _make_config(caps: BucketCaps) -> SimConfig:
    return SimConfig(
        caps=caps,
        enable_lean=False,
        enable_slide=False,
        enable_prone=False,
        enable_jump=False,
        enable_stamina=False,
        enable_bipod=False,
        enable_sights=False,
        enable_weapon_lowering=False,
        enable_explosives=False,
        enable_rays=False,
    )


def test_obs_layout_constants_and_width() -> None:
    assert OBS_LAYOUT_VERSION == 8
    assert BASE_OBS_DIM == 37
    assert ENEMY_LIGHT_SPOT_DIM == 10
    assert COOKING_OBS_DIM == 2
    assert L1_C4_ACTIVE_OBS_DIM == 1
    assert MACRO_OBS_DIM == 10
    assert OBS_FRAG_STOCK_IDX == 35
    assert OBS_THROW_BUSY_IDX == 36
    assert TEAMMATE_OBS_DIM == 20
    assert FLAT_ACTION_DIM == 21

    for rays in (0, 16, 32):
        caps = BucketCaps(rays=rays)
        assert l0_obs_dim(caps) == 205 + 3 * rays
        assert obs_dim(caps) == 223 + 3 * rays
        assert (
            obs_dim(caps)
            == BASE_OBS_DIM
            + 3 * rays
            + TACTICAL_OBS_DIM
            + WEAPON_OBS_DIM
            + TEAMMATE_OBS_DIM
            + ENEMY_LIGHT_SPOT_DIM
            + COOKING_OBS_DIM
            + ORDNANCE_STOCK_OBS_DIM
            + L1_C4_ACTIVE_OBS_DIM
            + MACRO_OBS_DIM
        )

    bias = default_flat_action_init_bias()
    assert len(bias) == FLAT_ACTION_DIM
    assert bias[FLAT_STANCE_SLICE[0] : FLAT_STANCE_SLICE[1]] == (0.0, 0.0, 0.0)
    assert bias[FLAT_DEPLOY_UTILITY_IDX] == 0.0
    w0, w1 = FLAT_WEAPON_SLOT_SLICE
    assert bias[w0] == 2.0  # keep (~90.6%)
    assert bias[w0 + 1] == -0.5  # primary (~7.4%)
    assert bias[w0 + 2] == -2.5  # secondary (~1.0%)
    assert bias[w0 + 3] == -2.5  # knife (~1.0%)
    assert bias[FLAT_SIDERAIL_IDX] == 0.0  # siderail
    slot_probs = np.asarray(jax.nn.softmax(jnp.asarray(bias[w0:w1], dtype=jnp.float32)))
    assert slot_probs[0] > 0.85  # keep strongly favored at init
    assert slot_probs[2] < 0.02  # secondary rare
    assert slot_probs[3] < 0.02  # knife rare


def test_ego_velocity_and_translation_invariance() -> None:
    caps = BucketCaps(agents=2, rays=0)
    cfg = _make_config(caps)
    tables = _make_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)

    # Yaw 90 deg -> fwd = (0, 1), right = (1, 0).
    agents = state.agents._replace(
        pos=jnp.asarray([[[10.0, 20.0, 5.0], [110.0, 20.0, 5.0]]], dtype=jnp.float32),
        vel=jnp.asarray([[[150.0, 300.0, 150.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[90.0, 0.0]], dtype=jnp.float32),
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        frag_stock=jnp.asarray([[2, 0]], dtype=jnp.int16),
        throw_busy_timer=jnp.asarray([[0.5 * DEFAULT_THROW_BUSY_SECONDS, 0.0]], dtype=jnp.float32),
    )
    s0 = state._replace(agents=agents)
    obs0 = build_obs(s0, cfg, max_ticks=100, tables=tables)

    assert obs0.shape == (1, 2, obs_dim(caps))
    # vel_fwd = dot((150, 300), (0, 1)) / 300 = 1.0
    # vel_right = dot((150, 300), (1, 0)) / 300 = 0.5
    # vel_up = 150 / 300 = 0.5
    np.testing.assert_allclose(np.asarray(obs0[0, 0, 0:3]), [1.0, 0.5, 0.5], atol=1e-5)
    np.testing.assert_allclose(float(obs0[0, 0, OBS_FRAG_STOCK_IDX]), 0.5, atol=1e-5)
    np.testing.assert_allclose(float(obs0[0, 0, OBS_THROW_BUSY_IDX]), 0.5, atol=1e-5)

    # Translating the entire world must leave the ego-relative observation identical.
    shift = jnp.asarray([[[5000.0, -3000.0, 250.0]]], dtype=jnp.float32)
    s_shifted = s0._replace(agents=s0.agents._replace(pos=s0.agents.pos + shift))
    obs_shifted = build_obs(s_shifted, cfg, max_ticks=100, tables=tables)
    np.testing.assert_allclose(np.asarray(obs_shifted), np.asarray(obs0), atol=1e-5)


def test_weapon_posture_gear_and_reload_obs_channels() -> None:
    caps = BucketCaps(agents=2, rays=0)
    cfg = _make_config(caps)
    tables = _make_tables(caps, can_reload_crawl=(False, True))
    state = init_empty_state(jax.random.PRNGKey(1), 1, caps)

    motor = state.agents.motor._replace(
        stance_timer=jnp.asarray([[0.25, 0.0]], dtype=jnp.float32),
        crawl_time=jnp.asarray([[CRAWL_LOWER_SECONDS + 0.1, CRAWL_LOWER_SECONDS + 0.1]], dtype=jnp.float32),
        weapon_ready_timer=jnp.asarray([[0.0, 0.0]], dtype=jnp.float32),
        wall_blocked=jnp.asarray([[False, True]], dtype=jnp.bool_),
    )
    weapon = state.agents.weapon._replace(
        slot=jnp.asarray([[1, 0]], dtype=jnp.int8),
        weapon_id=jnp.asarray([[0, 1]], dtype=jnp.int32),
        other_slot_weapon_id=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int32),
        other_slot_clip=jnp.asarray([[15, 30]], dtype=jnp.int16),
        reload_kind=jnp.asarray([[RELOAD_DRY, RELOAD_NONE]], dtype=jnp.int8),
        reload_elapsed=jnp.asarray([[2.5, 4.0]], dtype=jnp.float32),
        draw_timer=jnp.asarray([[1.5, 0.6]], dtype=jnp.float32),
        fire_cooldown=jnp.asarray([[0.9, 1.2]], dtype=jnp.float32),
    )
    agents = state.agents._replace(
        stance=jnp.asarray([[STANCE_PRONE, STANCE_PRONE]], dtype=jnp.int8),
        on_ladder=jnp.asarray([[True, False]], dtype=jnp.bool_),
        on_ground=jnp.asarray([[True, True]], dtype=jnp.bool_),
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        motor=motor,
        weapon=weapon,
    )
    gear = init_gear_state(
        1,
        caps,
        has_light=jnp.asarray([[True, False]], dtype=jnp.bool_),
        has_laser=jnp.asarray([[False, False]], dtype=jnp.bool_),
    )._replace(light_on=jnp.asarray([[True, False]], dtype=jnp.bool_))
    obs = build_obs(state._replace(agents=agents, gear=gear), cfg, max_ticks=100, tables=tables)

    # Agent 0: on_ladder=1, stance_changing=1, slot=1, has_other=1, other_ammo=0.5,
    # reloading=1 -> reload_elapsed_norm=0.25, weapon_ready_norm=0.0, gun_lowered=1,
    # crawl_blocks_reload=1 (weapon 0 disallows crawl reload), has_light=1, light_on=1.
    np.testing.assert_allclose(float(obs[0, 0, 11]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 12]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 20]), 0.5, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 21]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 22]), 0.5, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 23]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 24]), 0.25, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 25]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 26]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 27]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 28]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 29]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 0, 30]), 1.0, atol=1e-5)

    # Agent 1: not reloading -> reload_elapsed_norm=0.0, weapon_ready_norm=max(0.6, 1.2)/3=0.4,
    # has_other=0 -> other_slot_ammo_norm=0.0, crawl_blocks_reload=0 (weapon 1 allows crawl reload),
    # has_light=0, light_on=0.
    np.testing.assert_allclose(float(obs[0, 1, 11]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 12]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 20]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 21]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 22]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 23]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 24]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 25]), 0.4, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 26]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 27]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 28]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 29]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(obs[0, 1, 30]), 0.0, atol=1e-5)


def test_clock_and_objective_zone_cache_obs_channels() -> None:
    caps = BucketCaps(agents=2, rays=0)
    cfg = _make_config(caps)
    # Stage 0: capture point at (0,0,0), radius 100, is_cache=0.
    # Stage 1: weapon cache at (0,0,0), radius 100, is_cache=1.
    zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 100.0, 0.0],
            [0.0, 0.0, 0.0, 100.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(caps, objective_zones=zones)
    state = init_empty_state(jax.random.PRNGKey(2), 3, caps)

    # Place both security (agent 0) and insurgent (agent 1) inside the zone at (10, 0, 0).
    agents = state.agents._replace(
        pos=jnp.broadcast_to(jnp.asarray([[[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]], dtype=jnp.float32), (3, 2, 3)),
        team=jnp.broadcast_to(jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8), (3, 2)),
        alive=jnp.ones((3, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((3, 2), dtype=jnp.bool_),
    )
    ticks_per_sec = round(1.0 / cfg.dt)
    objectives = state.objectives._replace(
        stage=jnp.asarray([0, 0, 1], dtype=jnp.int16),
        cache_health=jnp.asarray([FULL_HEALTH, FULL_HEALTH, 100.0], dtype=jnp.float32),
        counterattack=jnp.asarray([False, True, False], dtype=jnp.bool_),
        counter_ticks=jnp.asarray([450 * ticks_per_sec, 60 * ticks_per_sec, 0], dtype=jnp.int32),
    )
    obs = build_obs(state._replace(agents=agents, objectives=objectives), cfg, max_ticks=100, tables=tables)

    # Macro block occupies the trailing MACRO_OBS_DIM=10 channels:
    # [0: team, 1: stage, 2: cap, 3: cache, 4: ctr, 5: round_rem, 6: ctr_rem, 7: in_zone, 8: contested, 9: is_cache].
    m0 = obs[:, 0, -MACRO_OBS_DIM:]
    # Lane 0: capture point, round clock 450s / 900s = 0.5, counterattack clock 0.0,
    # cache_health 0.0 (not a cache), in_capture_zone=1, contested=1, is_cache=0.
    np.testing.assert_allclose(float(m0[0, 3]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[0, 5]), 0.5, atol=1e-3)
    np.testing.assert_allclose(float(m0[0, 6]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[0, 7]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[0, 8]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[0, 9]), 0.0, atol=1e-5)

    # Lane 1: counterattack active, round clock 0.0, counterattack clock 60s / 120s = 0.5.
    np.testing.assert_allclose(float(m0[1, 5]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[1, 6]), 0.5, atol=1e-3)

    # Lane 2: weapon cache (stage 1), clock idle (0.0, 0.0), cache_health=0.5,
    # in_capture_zone=1, objective_contested=0 even with both teams present, is_cache=1.
    np.testing.assert_allclose(float(m0[2, 3]), 0.5, atol=1e-5)
    np.testing.assert_allclose(float(m0[2, 5]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[2, 6]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[2, 7]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[2, 8]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(m0[2, 9]), 1.0, atol=1e-5)


def test_teammate_obs_nearest_three_sorted_and_team_status() -> None:
    caps = BucketCaps(agents=8, rays=0)
    cfg = _make_config(caps)
    tables = _make_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(3), 1, caps)

    # Agents 0..5 on security (agent 5 dead), agent 6 on insurgent, agent 7 inactive.
    # Agent 0 at origin facing +X (yaw=0 -> fwd=(1,0), right=(0,-1)).
    # Visible living teammates of agent 0:
    #   agent 1 at (300, 0, 0)  -> dist 300, crouch (stance=1 -> 0.5)
    #   agent 2 at (100, 0, 0)  -> dist 100, stand  (stance=0 -> 0.0)
    #   agent 3 at (0, -200, 0) -> dist 200, prone  (stance=2 -> 1.0), dir_right=+1
    #   agent 4 at (500, 0, 0)  -> dist 500, stand  (visible but 4th farthest -> excluded from top-3)
    pos = jnp.asarray(
        [
            [
                [0.0, 0.0, 0.0],
                [300.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
                [0.0, -200.0, 0.0],
                [500.0, 0.0, 0.0],
                [50.0, 0.0, 0.0],
                [40.0, 0.0, 0.0],
                [20.0, 0.0, 0.0],
            ]
        ],
        dtype=jnp.float32,
    )
    stance = jnp.asarray(
        [[STANCE_STAND, STANCE_CROUCH, STANCE_STAND, STANCE_PRONE, STANCE_STAND, STANCE_STAND, STANCE_STAND, 0]],
        dtype=jnp.int8,
    )
    team = jnp.asarray(
        [[TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, 0]],
        dtype=jnp.int8,
    )
    alive = jnp.asarray([[True, True, True, True, True, False, True, True]], dtype=jnp.bool_)
    active = jnp.asarray([[True, True, True, True, True, True, True, False]], dtype=jnp.bool_)
    sight = jnp.ones((1, 8, 8), dtype=jnp.bool_)

    s = state._replace(
        agents=state.agents._replace(pos=pos, stance=stance, team=team, alive=alive, active_mask=active),
        perception=state.perception._replace(sight_matrix=sight),
    )
    obs = build_obs(s, cfg, max_ticks=100, tables=tables)
    tm_end = l0_obs_dim(caps) - ENEMY_LIGHT_SPOT_DIM - COOKING_OBS_DIM
    tm = np.asarray(obs[0, 0, tm_end - TEAMMATE_OBS_DIM : tm_end])

    # 5 of 6 active security agents alive; 4 living visible non-self allies.
    np.testing.assert_allclose(tm[0], 5.0 / 6.0, atol=1e-5)
    np.testing.assert_allclose(tm[1], np.tanh(4.0 / 4.0), atol=1e-5)

    # Slot 0: agent 2 (dist 100, fwd=1, right=0, up=0, stance=0)
    np.testing.assert_allclose(tm[2:8], [1.0, 1.0, 0.0, 0.0, 100.0 / MAX_RANGE, 0.0], atol=1e-5)
    # Slot 1: agent 3 (dist 200, fwd=0, right=1, up=0, stance=1.0)
    np.testing.assert_allclose(tm[8:14], [1.0, 0.0, 1.0, 0.0, 200.0 / MAX_RANGE, 1.0], atol=1e-5)
    # Slot 2: agent 1 (dist 300, fwd=1, right=0, up=0, stance=0.5)
    np.testing.assert_allclose(tm[14:20], [1.0, 1.0, 0.0, 0.0, 300.0 / MAX_RANGE, 0.5], atol=1e-5)

    # When sight_matrix hides all teammates, slots must be zero.
    s_blind = s._replace(perception=s.perception._replace(sight_matrix=jnp.zeros((1, 8, 8), dtype=jnp.bool_)))
    tm_none = np.asarray(
        build_obs(s_blind, cfg, max_ticks=100, tables=tables)[0, 0, tm_end - TEAMMATE_OBS_DIM : tm_end]
    )
    np.testing.assert_allclose(tm_none[0], 5.0 / 6.0, atol=1e-5)
    np.testing.assert_allclose(tm_none[1], 0.0, atol=1e-5)
    np.testing.assert_allclose(tm_none[2:], np.zeros((18,), dtype=np.float32), atol=1e-6)


def test_reload_elapsed_increments_and_resets_on_cancel_and_complete() -> None:
    caps = BucketCaps(agents=2, rays=0)
    cfg = _make_config(caps)
    tables = _make_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(4), 1, caps)
    wt = default_ballistics_tables()
    dt = float(cfg.dt)

    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            weapon_id=jnp.zeros((1, 2), dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[5, 30]], dtype=jnp.int16),
            ammo_reserve=jnp.asarray([[60, 60]], dtype=jnp.int16),
            other_slot_weapon_id=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int32),
            other_slot_clip=jnp.asarray([[12, 0]], dtype=jnp.int16),
            other_slot_reserve=jnp.asarray([[24, 0]], dtype=jnp.int16),
        ),
    )

    # Start reload on tick 0: reload_elapsed resets to 0.0 on reload start.
    reload_act = idle_sim_action(1, 2).combat._replace(reload=jnp.asarray([[True, False]], dtype=jnp.bool_))
    out0 = step_ballistics(jax.random.PRNGKey(5), agents, state.perception, reload_act, tables, cfg)
    assert int(out0.agents.weapon.reload_kind[0, 0]) > 0
    np.testing.assert_allclose(float(out0.agents.weapon.reload_elapsed[0, 0]), 0.0, atol=1e-6)

    # Next tick while reloading: reload_elapsed increments by dt.
    idle_c = idle_sim_action(1, 2).combat
    out1 = step_ballistics(jax.random.PRNGKey(6), out0.agents, state.perception, idle_c, tables, cfg)
    np.testing.assert_allclose(float(out1.agents.weapon.reload_elapsed[0, 0]), dt, atol=1e-6)

    # Cancel reload via slot switch -> reload_elapsed resets to 0.0.
    cancel_c = idle_c._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))
    out_cancel = step_ballistics(jax.random.PRNGKey(7), out1.agents, state.perception, cancel_c, tables, cfg)
    assert int(out_cancel.agents.weapon.reload_kind[0, 0]) == 0
    np.testing.assert_allclose(float(out_cancel.agents.weapon.reload_elapsed[0, 0]), 0.0, atol=1e-6)

    # Complete reload -> reload_elapsed resets to 0.0.
    almost_done = out1.agents._replace(
        weapon=out1.agents.weapon._replace(reload_timer=jnp.asarray([[0.5 * dt, 0.0]], dtype=jnp.float32))
    )
    assert float(wt.reload_time_tactical[0]) > 0.0
    out_done = step_ballistics(jax.random.PRNGKey(8), almost_done, state.perception, idle_c, tables, cfg)
    assert int(out_done.agents.weapon.reload_kind[0, 0]) == 0
    np.testing.assert_allclose(float(out_done.agents.weapon.reload_elapsed[0, 0]), 0.0, atol=1e-6)


def test_flat_action_switch_slot_and_light_on() -> None:
    caps = BucketCaps(agents=2, rays=0)
    cfg = _make_config(caps)
    tables = _make_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(9), 1, caps)

    # Primary (slot 0): weapon 0 with 17/90; Secondary (slot 1): weapon 1 with 12/36.
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[17, 30]], dtype=jnp.int16),
            ammo_reserve=jnp.asarray([[90, 90]], dtype=jnp.int16),
            other_slot_weapon_id=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int32),
            other_slot_clip=jnp.asarray([[12, 0]], dtype=jnp.int16),
            other_slot_reserve=jnp.asarray([[36, 0]], dtype=jnp.int16),
        ),
    )
    gear = init_gear_state(
        1,
        caps,
        has_light=jnp.asarray([[True, False]], dtype=jnp.bool_),
        has_laser=jnp.asarray([[False, False]], dtype=jnp.bool_),
    )
    s0 = state._replace(agents=agents, gear=gear)

    # 4-way weapon_slot choice 2 -> switch to slot 1; siderail > 0 -> light ON.
    flat_to_sec = (
        jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
        .at[0, FLAT_WEAPON_SLOT_SLICE[0] + 2]
        .set(1.0)
        .at[0, FLAT_SIDERAIL_IDX]
        .set(0.5)
    )
    act_sec = decode_flat_action(flat_to_sec, 1, 2, controlled_agent=0)
    assert int(act_sec.combat.switch_slot[0, 0]) == 1
    assert int(act_sec.combat.switch_slot[0, 1]) == NO_INDEX
    assert act_sec.gear_toggles is not None
    assert bool(act_sec.gear_toggles[0, 0, 0]) is True

    s1, out1 = sim_step(jax.random.PRNGKey(10), s0, act_sec, tables, cfg, max_ticks=100)
    assert int(s1.agents.weapon.slot[0, 0]) == 1
    assert int(s1.agents.weapon.weapon_id[0, 0]) == 1
    assert int(s1.agents.weapon.ammo_in_clip[0, 0]) == 12
    assert int(s1.agents.weapon.ammo_reserve[0, 0]) == 36
    assert int(s1.agents.weapon.other_slot_weapon_id[0, 0]) == 0
    assert int(s1.agents.weapon.other_slot_clip[0, 0]) == 17
    assert int(s1.agents.weapon.other_slot_reserve[0, 0]) == 90
    assert s1.gear is not None
    assert bool(s1.gear.light_on[0, 0]) is True
    assert bool(s1.gear.light_on[0, 1]) is False
    np.testing.assert_allclose(float(out1.obs[0, 0, 20]), 0.5, atol=1e-5)
    np.testing.assert_allclose(float(out1.obs[0, 0, 28]), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(out1.obs[0, 0, 29]), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(out1.obs[0, 0, 30]), 1.0, atol=1e-5)

    # Once draw finishes, 4-way weapon_slot choice 1 (idx 15) -> switch back to slot 0; action idx 18 <= 0 -> light OFF.
    s1_ready = s1._replace(
        agents=s1.agents._replace(
            weapon=s1.agents.weapon._replace(draw_timer=jnp.zeros_like(s1.agents.weapon.draw_timer))
        )
    )
    flat_to_pri = (
        jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
        .at[0, FLAT_WEAPON_SLOT_SLICE[0] + 1]
        .set(1.0)
        .at[0, FLAT_SIDERAIL_IDX]
        .set(-0.5)
    )
    act_pri = decode_flat_action(flat_to_pri, 1, 2, controlled_agent=0)
    assert int(act_pri.combat.switch_slot[0, 0]) == 0
    s2, out2 = sim_step(jax.random.PRNGKey(11), s1_ready, act_pri, tables, cfg, max_ticks=100)
    assert int(s2.agents.weapon.slot[0, 0]) == 0
    assert int(s2.agents.weapon.weapon_id[0, 0]) == 0
    assert int(s2.agents.weapon.ammo_in_clip[0, 0]) == 17
    assert int(s2.agents.weapon.ammo_reserve[0, 0]) == 90
    assert int(s2.agents.weapon.other_slot_weapon_id[0, 0]) == 1
    assert int(s2.agents.weapon.other_slot_clip[0, 0]) == 12
    assert s2.gear is not None
    assert bool(s2.gear.light_on[0, 0]) is False
    np.testing.assert_allclose(float(out2.obs[0, 0, 30]), 0.0, atol=1e-5)


def test_per_agent_decoder_and_level0_env_spec() -> None:
    # All-zero weapon_slot keeps current slot; choice 2 switches to secondary; siderail toggles light.
    per_agent = jnp.zeros((1, 2, FLAT_ACTION_DIM), dtype=jnp.float32)
    per_agent = per_agent.at[0, 1, FLAT_WEAPON_SLOT_SLICE[0] + 2].set(1.0).at[0, 1, FLAT_SIDERAIL_IDX].set(0.2)
    decoded_pa = decode_per_agent_flat_actions(per_agent)
    assert int(decoded_pa.combat.switch_slot[0, 0]) == NO_INDEX
    assert int(decoded_pa.combat.switch_slot[0, 1]) == 1
    assert decoded_pa.gear_toggles is not None
    assert bool(decoded_pa.gear_toggles[0, 0, 0]) is False
    assert bool(decoded_pa.gear_toggles[0, 1, 0]) is True

    # Level-0 env spec uses FLAT_ACTION_DIM == 16 and compact l0_obs_dim == 205 + 3 * rays.
    caps_rays = BucketCaps(agents=2, rays=16)
    cfg_rays = SimConfig(caps=caps_rays, enable_rays=True)
    spec, _, _ = make_level0_env(_make_tables(caps_rays), cfg_rays, batch_size=1, max_ticks=16)
    assert spec.action_spec.shape == (FLAT_ACTION_DIM,)
    assert spec.obs_spec.shape == (205 + 3 * 16,)


def test_knife_obs_encoding_enemy_props_layout_decoder_and_empty_gun_gating() -> None:
    """Verify v8 slot encoding (0/0.5/1.0), v7 conversion, enemy knife props, layout decoder, and empty-gun gating."""
    caps = BucketCaps(agents=3, rays=0)
    cfg = _make_config(caps)
    tables = _make_tables(caps)
    st = init_empty_state(jax.random.PRNGKey(42), 1, caps)
    agents = st.agents._replace(
        alive=jnp.ones((1, 3), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 3), dtype=jnp.bool_),
        team=jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        weapon=st.agents.weapon._replace(
            slot=jnp.asarray([[0, 1, WEAPON_SLOT_KNIFE]], dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[0, 0, 0]], dtype=jnp.int16),
            ammo_reserve=jnp.asarray([[30, 30, 30]], dtype=jnp.int16),
        ),
    )
    st = st._replace(agents=agents)

    # 1. Self weapon slot obs: v8 emits 0.0 / 0.5 / 1.0; v8_obs_to_v7_obs maps > 0.25 -> 1.0.
    obs_v8 = build_obs(st, cfg, max_ticks=100, tables=tables)
    np.testing.assert_allclose(np.asarray(obs_v8[0, :, OBS_WEAPON_SLOT_IDX]), [0.0, 0.5, 1.0], atol=1e-5)
    obs_v7 = v8_obs_to_v7_obs(obs_v8, num_rays=0)
    np.testing.assert_allclose(np.asarray(obs_v7[0, :, OBS_WEAPON_SLOT_IDX]), [0.0, 1.0, 1.0], atol=1e-5)

    # 2. Enemy holding knife emits knife theater props (not stowed rifle props).
    w_known, w_props = agent_enemy_weapon_props(st, tables)
    assert bool(w_known[0, 2]) is True
    expected_knife = np.asarray(
        [np.tanh(60.0 / 100.0), np.tanh(79.0 / 15000.0), np.tanh((1.0 / 0.875) / 10.0), 0.0],
        dtype=np.float32,
    )
    np.testing.assert_allclose(np.asarray(w_props[0, 2]), expected_knife, atol=1e-5)

    # 3. Shared version-aware slice & decode helper handles v3 (17->16), v2 (26->25), and v4 (20->19).
    raw_v3 = jnp.zeros((1, 17), dtype=jnp.float32).at[0, 14].set(0.8).at[0, 15].set(0.9)
    act_v3 = decode_flat_action_for_layout(raw_v3, 1, 2, action_layout_version=LEGACY_V3_ACTION_LAYOUT_VERSION)
    assert int(act_v3.combat.switch_slot[0, 0]) == 1
    assert act_v3.gear_toggles is not None
    assert bool(act_v3.gear_toggles[0, 0, 0]) is True

    raw_v2 = jnp.zeros((1, 2, 26), dtype=jnp.float32).at[0, 0, 16 + 2].set(1.0)
    act_v2 = decode_per_agent_flat_actions_for_layout(raw_v2, action_layout_version=LEGACY_V2_ACTION_LAYOUT_VERSION)
    assert int(act_v2.ordnance.throw_kind[0, 0]) == 2

    raw_v4 = jnp.zeros((1, 20), dtype=jnp.float32).at[0, 17].set(1.0)
    act_v4 = decode_flat_action_for_layout(raw_v4, 1, 2, action_layout_version=LEGACY_V4_ACTION_LAYOUT_VERSION)
    assert int(act_v4.combat.switch_slot[0, 0]) == WEAPON_SLOT_KNIFE

    raw_v5 = jnp.zeros((1, 22), dtype=jnp.float32).at[0, FLAT_WEAPON_SLOT_SLICE[0] + 3].set(1.0)
    act_v5 = decode_flat_action_for_layout(raw_v5, 1, 2, action_layout_version=ACTION_LAYOUT_VERSION)
    assert int(act_v5.combat.switch_slot[0, 0]) == WEAPON_SLOT_KNIFE

    # 4. Dry-fire penalty does NOT trigger while holding the knife, while empty-gun idle
    # still charges when the stowed primary is empty with spare ammo (and is 0 when loaded).
    fire_act = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, FLAT_FIRE_IDX].set(1.0)
    pen_gun = float(_empty_reload_and_dry_fire_shaping(st, st, fire_act, controlled_agent=0)[0])
    pen_knife_empty = float(_empty_reload_and_dry_fire_shaping(st, st, fire_act, controlled_agent=2)[0])
    np.testing.assert_allclose(pen_gun, float(_DRY_FIRE_PENALTY + _EMPTY_GUN_IDLE_COST), atol=1e-6)
    np.testing.assert_allclose(pen_knife_empty, float(_EMPTY_GUN_IDLE_COST), atol=1e-6)
    st_loaded_pri = st._replace(
        agents=st.agents._replace(
            weapon=st.agents.weapon._replace(
                ammo_in_clip=st.agents.weapon.ammo_in_clip.at[0, 2].set(jnp.int16(30)),
            )
        )
    )
    pen_knife_loaded = float(
        _empty_reload_and_dry_fire_shaping(st_loaded_pri, st_loaded_pri, fire_act, controlled_agent=2)[0]
    )
    assert pen_knife_loaded == 0.0
