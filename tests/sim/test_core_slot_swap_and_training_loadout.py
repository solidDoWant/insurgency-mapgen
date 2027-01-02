"""Tests for empty-slot switch refusal, spare-mag preservation, prone floor lowering, and training loadouts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_slots
from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    FLAT_SIDERAIL_IDX,
    FLAT_WEAPON_SLOT_SLICE,
    make_level0_env_from_map_spec,
)
from mapgen.sim.core.ballistics import (
    PRONE_FLOOR_BLOCK_PITCH_DEG,
    RELOAD_TACTICAL,
    CombatAction,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.exams import make_l0_combat_env_from_map_spec
from mapgen.sim.core.map_bridge import (
    _build_ballistics_from_weapon_stats,
    default_game_weapon_stats_doc,
    default_game_weapon_timings_doc,
    extract_weapon_row,
)
from mapgen.sim.core.state import (
    MAX_SPARE_MAGS,
    NO_INDEX,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import build_obs, sim_reset
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    _build_level_env,
    _build_pfsp_env,
    default_training_map_spec,
)
from mapgen.sim.env_contract import ArraySpec
from mapgen.sim.rl_norm import init_running_stats
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, TrainerConfig


def _two_weapon_tables(caps: BucketCaps) -> SimStaticTables:
    """Build minimal static tables with two distinct weapons."""
    base = default_ballistics_tables()
    wt = base._replace(
        clip_size=jnp.asarray([30, 12], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.1, 0.2], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([2.0, 1.5], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.5, 1.8], dtype=jnp.float32),
        draw_time=jnp.asarray([0.5, 0.3], dtype=jnp.float32),
        sights_time=jnp.asarray([0.2, 0.15], dtype=jnp.float32),
        base_damage=jnp.asarray([45.0, 30.0], dtype=jnp.float32),
        min_damage=jnp.asarray([20.0, 15.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([500.0, 300.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2500.0, 1500.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7], [1.0, 3.0, 0.7]], dtype=jnp.float32),
        penetration_power=jnp.asarray([100.0, 50.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([1.0, 0.8], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.4, 0.3], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0, 8.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.03, 0.025], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.004, 0.006], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.01, 0.008], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.08, 0.1], dtype=jnp.float32),
        suppression_increment=jnp.asarray([30.0, 15.0], dtype=jnp.float32),
        closed_bolt=jnp.asarray([True, True], dtype=jnp.bool_),
        single_round=jnp.asarray([False, False], dtype=jnp.bool_),
        is_shotgun=jnp.asarray([False, False], dtype=jnp.bool_),
        can_reload_crawl=jnp.asarray([False, True], dtype=jnp.bool_),
        can_reload_sprint=jnp.asarray([True, True], dtype=jnp.bool_),
        can_reload_jump=jnp.asarray([False, False], dtype=jnp.bool_),
        recoil_aim_punch=jnp.asarray([0.5, 0.4], dtype=jnp.float32),
        recoil_base_scale=jnp.asarray([1.0, 1.0], dtype=jnp.float32),
        recoil_move_scale=jnp.asarray([1.5, 1.2], dtype=jnp.float32),
        recoil_stand_scale=jnp.asarray([1.0, 1.0], dtype=jnp.float32),
        recoil_crouch_scale=jnp.asarray([0.75, 0.8], dtype=jnp.float32),
        recoil_prone_scale=jnp.asarray([0.4, 0.5], dtype=jnp.float32),
        recoil_max_scale=jnp.asarray([2.0, 1.8], dtype=jnp.float32),
        recoil_bipod_scale=jnp.asarray([0.35, 0.5], dtype=jnp.float32),
    )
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
        weapon_tables=wt,
    )


def _zero_combat(batch_size: int, num_agents: int) -> CombatAction:
    return CombatAction(
        fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
        sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def test_switch_to_empty_slot_is_refused_and_preserves_firing_and_reload() -> None:
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    tables = _two_weapon_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[15, 30]], dtype=jnp.int16),
            ammo_reserve=jnp.asarray([[60, 60]], dtype=jnp.int16),
            other_slot_weapon_id=jnp.asarray([[NO_INDEX, NO_INDEX]], dtype=jnp.int32),
        ),
    )

    # Start a tactical reload, then order switch to empty slot 1: reload must continue untouched.
    reload_act = _zero_combat(1, 2)._replace(reload=jnp.asarray([[True, False]], dtype=jnp.bool_))
    r0 = step_ballistics(jax.random.PRNGKey(1), agents, state.perception, reload_act, tables, config)
    assert int(r0.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL
    timer_before = float(r0.agents.weapon.reload_timer[0, 0])

    switch_empty = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))
    r1 = step_ballistics(jax.random.PRNGKey(2), r0.agents, state.perception, switch_empty, tables, config)
    assert int(r1.agents.weapon.slot[0, 0]) == 0
    assert float(r1.agents.weapon.draw_timer[0, 0]) == 0.0
    assert int(r1.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL
    np.testing.assert_allclose(float(r1.agents.weapon.reload_timer[0, 0]), timer_before - config.dt, atol=1e-5)

    # Alternating switch_slot between 1 and 0 while holding fire must match baseline firing rate.
    ag_base = agents
    ag_spam = agents
    shots_base = 0
    shots_spam = 0
    for step_idx in range(10):
        k = jax.random.PRNGKey(100 + step_idx)
        fire_only = _zero_combat(1, 2)._replace(fire=jnp.asarray([[True, False]], dtype=jnp.bool_))
        target_slot = 1 if (step_idx % 2 == 0) else 0
        fire_and_spam = fire_only._replace(switch_slot=jnp.asarray([[target_slot, NO_INDEX]], dtype=jnp.int8))

        out_base = step_ballistics(k, ag_base, state.perception, fire_only, tables, config)
        out_spam = step_ballistics(k, ag_spam, state.perception, fire_and_spam, tables, config)
        shots_base += int(out_base.fired[0, 0])
        shots_spam += int(out_spam.fired[0, 0])
        ag_base = out_base.agents
        ag_spam = out_spam.agents
        assert int(ag_spam.weapon.slot[0, 0]) == 0
        assert float(ag_spam.weapon.draw_timer[0, 0]) == 0.0

    assert shots_base > 0
    assert shots_spam == shots_base

    # Even with slot_weapon_id present, a -1 entry in slot 1 is refused.
    wt_with_empty = tables.weapon_tables._replace(slot_weapon_id=jnp.asarray([0, NO_INDEX], dtype=jnp.int32))
    tables_with_empty = tables._replace(weapon_tables=wt_with_empty)
    r_tbl = step_ballistics(jax.random.PRNGKey(3), r0.agents, state.perception, switch_empty, tables_with_empty, config)
    assert int(r_tbl.agents.weapon.slot[0, 0]) == 0
    assert float(r_tbl.agents.weapon.draw_timer[0, 0]) == 0.0
    assert int(r_tbl.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL


def test_slot_swap_preserves_partial_spare_mags_without_repacking() -> None:
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    tables = _two_weapon_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(10), 1, caps)

    primary_mags = (
        jnp.zeros((1, 2, MAX_SPARE_MAGS), dtype=jnp.int16).at[0, 0, :3].set(jnp.asarray([10, 10, 10], dtype=jnp.int16))
    )
    secondary_mags = (
        jnp.zeros((1, 2, MAX_SPARE_MAGS), dtype=jnp.int16).at[0, 0, :2].set(jnp.asarray([7, 5], dtype=jnp.int16))
    )
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[15, 30]], dtype=jnp.int16),
            ammo_reserve=jnp.asarray([[30, 0]], dtype=jnp.int16),
            spare_mags=primary_mags,
            other_slot_weapon_id=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int32),
            other_slot_clip=jnp.asarray([[9, 0]], dtype=jnp.int16),
            other_slot_reserve=jnp.asarray([[12, 0]], dtype=jnp.int16),
            other_slot_spare_mags=secondary_mags,
        ),
    )

    to_sec = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))
    out_sec = step_ballistics(jax.random.PRNGKey(11), agents, state.perception, to_sec, tables, config)
    assert int(out_sec.agents.weapon.slot[0, 0]) == 1
    assert int(out_sec.agents.weapon.ammo_in_clip[0, 0]) == 9
    assert int(out_sec.agents.weapon.ammo_reserve[0, 0]) == 12
    assert np.array_equal(np.asarray(out_sec.agents.weapon.spare_mags[0, 0, :3]), np.asarray([7, 5, 0]))
    assert np.array_equal(np.asarray(out_sec.agents.weapon.other_slot_spare_mags[0, 0, :3]), np.asarray([10, 10, 10]))

    ready_sec = out_sec.agents._replace(
        weapon=out_sec.agents.weapon._replace(draw_timer=jnp.zeros_like(out_sec.agents.weapon.draw_timer))
    )
    to_pri = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[0, NO_INDEX]], dtype=jnp.int8))
    out_pri = step_ballistics(jax.random.PRNGKey(12), ready_sec, state.perception, to_pri, tables, config)
    assert int(out_pri.agents.weapon.slot[0, 0]) == 0
    assert int(out_pri.agents.weapon.ammo_in_clip[0, 0]) == 15
    assert int(out_pri.agents.weapon.ammo_reserve[0, 0]) == 30
    assert np.array_equal(np.asarray(out_pri.agents.weapon.spare_mags[0, 0, :4]), np.asarray([10, 10, 10, 0]))
    assert np.array_equal(np.asarray(out_pri.agents.weapon.other_slot_spare_mags[0, 0, :3]), np.asarray([7, 5, 0]))


def test_gun_lowered_obs_reflects_prone_floor_blocked() -> None:
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False, enable_weapon_lowering=True)
    tables = _two_weapon_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(20), 1, caps)
    base_agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[30, 30]], dtype=jnp.int16),
        ),
    )

    steep_down = float(PRONE_FLOOR_BLOCK_PITCH_DEG) - 5.0
    # Prone looking steeply downward: gun_lowered (channel 26) == 1.0 and shot is blocked.
    prone_down = state._replace(
        agents=base_agents._replace(
            stance=jnp.asarray([[STANCE_PRONE, STANCE_STAND]], dtype=jnp.int8),
            pitch=jnp.asarray([[steep_down, steep_down]], dtype=jnp.float32),
        )
    )
    obs_down = build_obs(prone_down, config, max_ticks=100, tables=tables)
    assert float(obs_down[0, 0, 26]) == 1.0
    assert float(obs_down[0, 1, 26]) == 0.0

    fire_both = _zero_combat(1, 2)._replace(fire=jnp.ones((1, 2), dtype=jnp.bool_))
    shot_out = step_ballistics(
        jax.random.PRNGKey(21), prone_down.agents, prone_down.perception, fire_both, tables, config
    )
    assert not bool(shot_out.fired[0, 0])
    assert bool(shot_out.fired[0, 1])

    # Prone looking level: gun_lowered == 0.0 and shot succeeds.
    prone_level = state._replace(
        agents=base_agents._replace(
            stance=jnp.asarray([[STANCE_PRONE, STANCE_PRONE]], dtype=jnp.int8),
            pitch=jnp.asarray([[0.0, 0.0]], dtype=jnp.float32),
        )
    )
    obs_level = build_obs(prone_level, config, max_ticks=100, tables=tables)
    assert float(obs_level[0, 0, 26]) == 0.0


def test_training_reset_initializes_secondary_weapons_and_lights_mix() -> None:
    map_spec = default_training_map_spec(num_agents=4, num_rays=16, enable_rays=True)
    batch_size = 32
    _, reset_l0, _ = make_level0_env_from_map_spec(map_spec, batch_size=batch_size, max_ticks=64)
    state_l0, obs_l0 = reset_l0(jax.random.PRNGKey(30), map_spec.tables)

    has_other = np.asarray(state_l0.agents.weapon.other_slot_weapon_id >= 0)
    frac_other = float(np.mean(has_other))
    assert 0.0 < frac_other < 1.0

    other_clip = np.asarray(state_l0.agents.weapon.other_slot_clip)
    other_res = np.asarray(state_l0.agents.weapon.other_slot_reserve)
    assert bool(np.all(other_clip[has_other] > 0))
    assert bool(np.all(other_res[has_other] > 0))
    assert bool(np.all(other_clip[~has_other] == 0))
    assert bool(np.all(other_res[~has_other] == 0))

    assert state_l0.gear is not None
    has_light = np.asarray(state_l0.gear.has_light)
    light_on = np.asarray(state_l0.gear.light_on)
    frac_light = float(np.mean(has_light))
    assert 0.0 < frac_light < 1.0
    assert not bool(np.any(light_on))

    # Controlled agent 0 observations match initialized secondary weapon & flashlight state.
    np.testing.assert_array_equal(np.asarray(obs_l0[:, 21]), has_other[:, 0].astype(np.float32))
    np.testing.assert_array_equal(np.asarray(obs_l0[:, 28]), has_light[:, 0].astype(np.float32))
    np.testing.assert_array_equal(np.asarray(obs_l0[:, 30]), np.zeros((batch_size,), dtype=np.float32))

    # Same mix holds through make_l0_combat_env_from_map_spec.
    _, reset_combat, _ = make_l0_combat_env_from_map_spec(map_spec, batch_size=batch_size, max_ticks=64)
    state_c, _ = reset_combat(jax.random.PRNGKey(31), map_spec.tables)
    assert state_c.gear is not None
    frac_other_c = float(jnp.mean(state_c.agents.weapon.other_slot_weapon_id >= 0))
    frac_light_c = float(jnp.mean(state_c.gear.has_light))
    assert 0.0 < frac_other_c < 1.0
    assert 0.0 < frac_light_c < 1.0
    assert not bool(jnp.any(state_c.gear.light_on))


def test_training_env_policy_orders_switch_slot_and_toggle_light() -> None:
    map_spec = default_training_map_spec(num_agents=4, num_rays=16, enable_rays=True)
    batch_size = 32

    for env_factory in (make_level0_env_from_map_spec, make_l0_combat_env_from_map_spec):
        _, reset_fn, step_fn = env_factory(map_spec, batch_size=batch_size, max_ticks=64)
        state0, _ = reset_fn(jax.random.PRNGKey(40), map_spec.tables)
        assert state0.gear is not None

        has_other0 = np.asarray(state0.agents.weapon.other_slot_weapon_id[:, 0] >= 0)
        has_light0 = np.asarray(state0.gear.has_light[:, 0])
        both_lanes = np.flatnonzero(has_other0 & has_light0)
        no_other_lanes = np.flatnonzero(~has_other0)
        no_light_lanes = np.flatnonzero(~has_light0)
        assert len(both_lanes) > 0
        assert len(no_other_lanes) > 0
        assert len(no_light_lanes) > 0

        # Order switch to slot 1 (4-way choice 2 -> channel 16) and weapon light ON (channel 18 = +1.0).
        act_on = (
            jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
            .at[:, FLAT_WEAPON_SLOT_SLICE[0] + 2]
            .set(1.0)
            .at[:, FLAT_SIDERAIL_IDX]
            .set(1.0)
        )
        state1, out1 = step_fn(jax.random.PRNGKey(41), state0, act_on, map_spec.tables)
        assert state1.gear is not None

        lane = int(both_lanes[0])
        assert int(state1.agents.weapon.slot[lane, 0]) == 1
        assert float(out1.obs[lane, 20]) == 0.5
        assert bool(state1.gear.light_on[lane, 0]) is True
        assert float(out1.obs[lane, 30]) == 1.0

        # Empty secondary slot refuses switch; unequipped light stays OFF.
        assert int(state1.agents.weapon.slot[int(no_other_lanes[0]), 0]) == 0
        assert bool(state1.gear.light_on[int(no_light_lanes[0]), 0]) is False

        # After draw finishes, order switch back to slot 0 (choice 1 -> ch 15) and weapon light OFF (ch 18 = -1.0).
        state1_ready = state1._replace(
            agents=state1.agents._replace(
                weapon=state1.agents.weapon._replace(draw_timer=jnp.zeros_like(state1.agents.weapon.draw_timer))
            )
        )
        act_off = (
            jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
            .at[:, FLAT_WEAPON_SLOT_SLICE[0] + 1]
            .set(1.0)
            .at[:, FLAT_SIDERAIL_IDX]
            .set(-1.0)
        )
        state2, out2 = step_fn(jax.random.PRNGKey(42), state1_ready, act_off, map_spec.tables)
        assert state2.gear is not None
        assert int(state2.agents.weapon.slot[lane, 0]) == 0
        assert float(out2.obs[lane, 20]) == 0.0
        assert bool(state2.gear.light_on[lane, 0]) is False
        assert float(out2.obs[lane, 30]) == 0.0


def test_pfsp_training_env_switches_slot_and_toggles_light() -> None:
    map_spec = default_training_map_spec(num_agents=4, num_rays=16, enable_rays=True)
    cfg = CoreTrainConfig(batch_size=32, max_ticks=64, hidden_dim=32, num_agents=4, num_rays=16)
    rl_cfg = TrainerConfig(hidden_dim=cfg.hidden_dim)
    probe_spec, _, _ = _build_level_env("level0", map_spec, cfg, stride=1, resolved_npc=None, track_pickups=False)
    probe_model = RecurrentActorCritic.from_spec(probe_spec, rl_cfg)
    init_opp_params = probe_model.init_params(jax.random.PRNGKey(49))
    assert isinstance(probe_spec.obs_spec, ArraySpec)
    init_opp_obs_stats = init_running_stats(probe_spec.obs_spec.shape)
    _, reset_fn, step_fn = _build_pfsp_env(
        "level0",
        map_spec,
        cfg,
        stride=1,
        rl_cfg=rl_cfg,
        init_opp_params=init_opp_params,
        init_opp_obs_stats=init_opp_obs_stats,
        track_pickups=False,
    )

    carry0, _ = reset_fn(jax.random.PRNGKey(50), map_spec.tables)
    sim0 = carry0.env_state
    assert sim0.gear is not None
    has_other0 = np.asarray(sim0.agents.weapon.other_slot_weapon_id[:, 0] >= 0)
    has_light0 = np.asarray(sim0.gear.has_light[:, 0])
    assert 0.0 < float(np.mean(has_other0)) < 1.0
    assert 0.0 < float(np.mean(has_light0)) < 1.0
    assert not bool(jnp.any(sim0.gear.light_on))

    both_lanes = np.flatnonzero(has_other0 & has_light0)
    assert len(both_lanes) > 0
    lane = int(both_lanes[0])

    act_on = (
        jnp.zeros((cfg.batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
        .at[:, FLAT_WEAPON_SLOT_SLICE[0] + 2]
        .set(1.0)
        .at[:, FLAT_SIDERAIL_IDX]
        .set(1.0)
    )
    carry1, out1 = step_fn(jax.random.PRNGKey(51), carry0, act_on, map_spec.tables)
    assert carry1.env_state.gear is not None
    assert int(carry1.env_state.agents.weapon.slot[lane, 0]) == 1
    assert bool(carry1.env_state.gear.light_on[lane, 0]) is True
    assert float(out1.obs[lane, 30]) == 1.0

    carry1_ready = carry1._replace(
        env_state=carry1.env_state._replace(
            agents=carry1.env_state.agents._replace(
                weapon=carry1.env_state.agents.weapon._replace(
                    draw_timer=jnp.zeros_like(carry1.env_state.agents.weapon.draw_timer)
                )
            )
        )
    )
    act_off = (
        jnp.zeros((cfg.batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
        .at[:, FLAT_WEAPON_SLOT_SLICE[0] + 1]
        .set(1.0)
        .at[:, FLAT_SIDERAIL_IDX]
        .set(-1.0)
    )
    carry2, out2 = step_fn(jax.random.PRNGKey(52), carry1_ready, act_off, map_spec.tables)
    assert carry2.env_state.gear is not None
    assert int(carry2.env_state.agents.weapon.slot[lane, 0]) == 0
    assert bool(carry2.env_state.gear.light_on[lane, 0]) is False
    assert float(out2.obs[lane, 30]) == 0.0


def test_sim_reset_draws_slot1_only_from_secondary_weapons() -> None:
    """Slot 1 (other_slot_weapon_id) must draw strictly from theater secondary weapons and never duplicate slot 0."""
    doc = default_game_weapon_stats_doc()
    assert doc is not None
    wt = _build_ballistics_from_weapon_stats(doc)
    assert wt.secondary_weapon_ids is not None
    assert int(wt.secondary_weapon_ids.shape[0]) > 0

    slot_map = weapon_slots.load()["weapons"]
    sec_set = {int(x) for x in np.asarray(wt.secondary_weapon_ids).tolist()}
    weapons = doc["weapons"]
    ammo = doc["ammo"]
    timings = default_game_weapon_timings_doc()
    cocking = timings.get("cocking")
    ordered_names = [
        name
        for name in sorted(weapons)
        if extract_weapon_row(weapons[name], ammo, weapon_name=name, cocking_map=cocking) is not None
    ]
    for idx in sec_set:
        assert slot_map[ordered_names[idx]]["slot"] == "secondary"

    caps = BucketCaps(agents=16, areas=16, rays=0)
    tables = _two_weapon_tables(caps)._replace(weapon_tables=wt)
    cfg = SimConfig(caps=caps, enable_rays=False, enable_gear_toggles=True)
    state, _ = sim_reset(jax.random.PRNGKey(123), tables, cfg, batch_size=64)

    primary = np.asarray(state.agents.weapon.weapon_id)
    secondary = np.asarray(state.agents.weapon.other_slot_weapon_id)
    has_sec = secondary >= 0
    assert int(np.sum(has_sec)) > 500  # ~75% of 1024 bots
    drawn_sec = secondary[has_sec]
    assert set(drawn_sec.tolist()).issubset(sec_set)
    assert int(np.sum(primary[has_sec] == drawn_sec)) == 0
