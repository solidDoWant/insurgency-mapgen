"""Tests for weapon draw commitment: ignoring new switch requests while draw_timer > 0."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.ballistics import CombatAction, default_ballistics_tables, step_ballistics
from mapgen.sim.core.explosives import ORD_FRAG
from mapgen.sim.core.state import (
    NO_INDEX,
    PICKUP_FIREARM,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
    init_pickup_state,
)
from mapgen.sim.core.step import sim_step
from mapgen.sim.core.step_actions import idle_sim_action, step_pickups


def _make_tables(caps: BucketCaps, *, draw_times: tuple[float, float] = (0.4, 0.4)) -> SimStaticTables:
    base = default_ballistics_tables()
    wt = base._replace(
        clip_size=jnp.asarray([30, 15], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.1, 0.15], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([2.0, 1.5], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.5, 1.8], dtype=jnp.float32),
        draw_time=jnp.asarray(draw_times, dtype=jnp.float32),
        put_away_time=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        first_draw_time=jnp.asarray(draw_times, dtype=jnp.float32),
        put_away_empty_time=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        draw_empty_time=jnp.asarray(draw_times, dtype=jnp.float32),
        sights_time=jnp.asarray([0.2, 0.15], dtype=jnp.float32),
        base_damage=jnp.asarray([45.0, 30.0], dtype=jnp.float32),
        min_damage=jnp.asarray([20.0, 15.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([500.0, 300.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2500.0, 1500.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7], [1.0, 3.0, 0.7]], dtype=jnp.float32),
        penetration_power=jnp.asarray([80.0, 40.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([1.0, 0.8], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.3, 0.2], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0, 8.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.02, 0.02], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.002, 0.004], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.01, 0.01], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.08, 0.08], dtype=jnp.float32),
        suppression_increment=jnp.asarray([40.0, 20.0], dtype=jnp.float32),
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
        has_melee=jnp.asarray(True, dtype=jnp.bool_),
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


def _two_slot_state(caps: BucketCaps) -> SimState:
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]]], dtype=jnp.float32),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[30, 30]], dtype=jnp.int16),
            ammo_reserve=jnp.asarray([[90, 90]], dtype=jnp.int16),
            other_slot_weapon_id=jnp.asarray([[1, 1]], dtype=jnp.int32),
            other_slot_clip=jnp.asarray([[15, 15]], dtype=jnp.int16),
            other_slot_reserve=jnp.asarray([[45, 45]], dtype=jnp.int16),
            racked=jnp.ones((1, 2), dtype=jnp.bool_),
            other_slot_racked=jnp.ones((1, 2), dtype=jnp.bool_),
        ),
    )
    return state._replace(agents=agents)


def test_switch_requests_ignored_while_draw_timer_active_and_draw_completes() -> None:
    """New weapon switch requests while draw_timer > 0 are ignored so the current draw finishes."""
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    tables = _make_tables(caps, draw_times=(0.4, 0.4))
    state = _two_slot_state(caps)

    to_sec = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))
    to_pri = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[0, NO_INDEX]], dtype=jnp.int8))
    to_knife = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[WEAPON_SLOT_KNIFE, NO_INDEX]], dtype=jnp.int8))

    # Tick 0: switch primary (0) -> secondary (1), draw_timer starts at 0.4s.
    out0 = step_ballistics(jax.random.PRNGKey(1), state.agents, state.perception, to_sec, tables, config)
    assert int(out0.agents.weapon.slot[0, 0]) == 1
    assert int(out0.agents.weapon.weapon_id[0, 0]) == 1
    assert int(out0.agents.weapon.ammo_in_clip[0, 0]) == 15
    np.testing.assert_allclose(float(out0.agents.weapon.draw_timer[0, 0]), 0.4, atol=1e-6)

    # Tick 1: request switch back to primary while draw_timer=0.4 -> ignored, timer decrements to 0.3.
    out1 = step_ballistics(jax.random.PRNGKey(2), out0.agents, state.perception, to_pri, tables, config)
    assert int(out1.agents.weapon.slot[0, 0]) == 1
    assert int(out1.agents.weapon.weapon_id[0, 0]) == 1
    assert int(out1.agents.weapon.ammo_in_clip[0, 0]) == 15
    np.testing.assert_allclose(float(out1.agents.weapon.draw_timer[0, 0]), 0.3, atol=1e-6)

    # Tick 2: request switch to knife while draw_timer=0.3 -> ignored, timer decrements to 0.2.
    out2 = step_ballistics(jax.random.PRNGKey(3), out1.agents, state.perception, to_knife, tables, config)
    assert int(out2.agents.weapon.slot[0, 0]) == 1
    assert int(out2.agents.weapon.weapon_id[0, 0]) == 1
    np.testing.assert_allclose(float(out2.agents.weapon.draw_timer[0, 0]), 0.2, atol=1e-6)

    # Tick 3: request switch back to primary while draw_timer=0.2 -> ignored, timer decrements to 0.1.
    out3 = step_ballistics(jax.random.PRNGKey(4), out2.agents, state.perception, to_pri, tables, config)
    assert int(out3.agents.weapon.slot[0, 0]) == 1
    np.testing.assert_allclose(float(out3.agents.weapon.draw_timer[0, 0]), 0.1, atol=1e-6)

    # Tick 4: request switch back to primary while draw_timer=0.1 -> ignored, timer reaches exact 0.0.
    out4 = step_ballistics(jax.random.PRNGKey(5), out3.agents, state.perception, to_pri, tables, config)
    assert int(out4.agents.weapon.slot[0, 0]) == 1
    assert float(out4.agents.weapon.draw_timer[0, 0]) == 0.0

    # Tick 5: now draw_timer == 0.0, so switching back to primary succeeds normally.
    out5 = step_ballistics(jax.random.PRNGKey(6), out4.agents, state.perception, to_pri, tables, config)
    assert int(out5.agents.weapon.slot[0, 0]) == 0
    assert int(out5.agents.weapon.weapon_id[0, 0]) == 0
    assert int(out5.agents.weapon.ammo_in_clip[0, 0]) == 30
    np.testing.assert_allclose(float(out5.agents.weapon.draw_timer[0, 0]), 0.4, atol=1e-6)


def test_alternating_switch_spam_cannot_flicker_or_prevent_firing() -> None:
    """Alternating switch orders every tick cannot reset draw_timer; agent completes draw and fires."""
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    tables = _make_tables(caps, draw_times=(0.3, 0.3))
    state = _two_slot_state(caps)

    cur = state.agents
    # Tick 0: switch to secondary (draw_timer = 0.3s).
    to_sec_fire = _zero_combat(1, 2)._replace(
        fire=jnp.asarray([[True, False]], dtype=jnp.bool_),
        switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8),
    )
    out0 = step_ballistics(jax.random.PRNGKey(10), cur, state.perception, to_sec_fire, tables, config)
    assert int(out0.agents.weapon.slot[0, 0]) == 1
    assert not bool(out0.fired[0, 0])
    cur = out0.agents

    # Ticks 1..3: spam switch back to primary while holding fire.
    # Draw completes on tick 3 (0.3 -> 0.2 -> 0.1 -> 0.0) and agent fires its secondary on tick 3!
    to_pri_fire = _zero_combat(1, 2)._replace(
        fire=jnp.asarray([[True, False]], dtype=jnp.bool_),
        switch_slot=jnp.asarray([[0, NO_INDEX]], dtype=jnp.int8),
    )
    fired_ticks = []
    for tick in range(1, 4):
        out = step_ballistics(jax.random.PRNGKey(10 + tick), cur, state.perception, to_pri_fire, tables, config)
        assert int(out.agents.weapon.slot[0, 0]) == 1
        fired_ticks.append(bool(out.fired[0, 0]))
        cur = out.agents

    assert fired_ticks == [False, False, True]
    assert float(cur.weapon.draw_timer[0, 0]) == 0.0
    assert int(cur.weapon.ammo_in_clip[0, 0]) == 14


def test_forced_system_transitions_still_work_during_draw_timer() -> None:
    """Ground firearm pickup and grenade throw hand-busy still work cleanly with draw commitment."""
    caps = BucketCaps(agents=2, rays=0, pickups=2)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False, enable_pickups=True)
    tables = _make_tables(caps, draw_times=(0.4, 0.4))
    state = _two_slot_state(caps)

    # Start a draw to secondary (slot 1, draw_timer=0.4).
    to_sec = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))
    out_sw = step_ballistics(jax.random.PRNGKey(20), state.agents, state.perception, to_sec, tables, config)
    assert int(out_sw.agents.weapon.slot[0, 0]) == 1
    assert float(out_sw.agents.weapon.draw_timer[0, 0]) > 0.0

    # 1. Firearm pickup while draw_timer > 0 still swaps the primary weapon slot (other_slot_weapon_id).
    pickups = init_pickup_state(1, caps)
    pickups = pickups._replace(
        item_active=jnp.asarray([[True, False]], dtype=jnp.bool_),
        item_pos=jnp.asarray([[[0.0, 0.0, 0.0], [999.0, 999.0, 0.0]]], dtype=jnp.float32),
        item_kind=jnp.asarray([[PICKUP_FIREARM, 0]], dtype=jnp.int8),
        item_weapon_id=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int32),
    )
    want_pickup = jnp.asarray([[True, False]], dtype=jnp.bool_)
    p_out = step_pickups(out_sw.agents, pickups, want_pickup)
    assert bool(p_out.picked_up[0, 0])
    assert p_out.agents is not None
    assert int(p_out.agents.weapon.other_slot_weapon_id[0, 0]) == 1
    assert int(p_out.agents.weapon.slot[0, 0]) == 1

    # 2. Grenade throw during active draw commits to throw without corrupting active slot,
    #    and switching works once draw_timer == 0 and throw_busy_timer == 0.
    ag_with_frag = out_sw.agents._replace(frag_stock=jnp.asarray([[1, 0]], dtype=jnp.int16))
    s_throw = state._replace(agents=ag_with_frag)
    throw_act = idle_sim_action(1, 2)
    throw_act = throw_act._replace(
        ordnance=throw_act.ordnance._replace(throw_kind=jnp.asarray([[ORD_FRAG, 0]], dtype=jnp.int8)),
        combat=throw_act.combat._replace(switch_slot=jnp.asarray([[0, NO_INDEX]], dtype=jnp.int8)),
    )
    s_after_throw, _ = sim_step(jax.random.PRNGKey(21), s_throw, throw_act, tables, config, max_ticks=100)
    assert int(s_after_throw.agents.weapon.slot[0, 0]) == 1
    assert float(s_after_throw.agents.throw_busy_timer[0, 0]) > 0.0

    # Advance idle ticks until both draw_timer and throw_busy_timer reach 0, then switch to primary.
    cur_s = s_after_throw
    idle_act = idle_sim_action(1, 2)
    for idx in range(30):
        cur_s, _ = sim_step(jax.random.PRNGKey(30 + idx), cur_s, idle_act, tables, config, max_ticks=100)
    assert float(cur_s.agents.weapon.draw_timer[0, 0]) == 0.0
    assert float(cur_s.agents.throw_busy_timer[0, 0]) == 0.0

    switch_pri_act = idle_act._replace(
        combat=idle_act.combat._replace(switch_slot=jnp.asarray([[0, NO_INDEX]], dtype=jnp.int8))
    )
    s_final, _ = sim_step(jax.random.PRNGKey(99), cur_s, switch_pri_act, tables, config, max_ticks=100)
    assert int(s_final.agents.weapon.slot[0, 0]) == 0
    assert float(s_final.agents.weapon.draw_timer[0, 0]) > 0.0
