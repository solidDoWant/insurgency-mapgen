"""Unit tests for reachable-objective routing and multi-stage cache clearing in ``scripted_policy``."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import (
    ScriptedPolicyParams,
    default_scripted_params,
    map_spec_from_simmap,
    scripted_sim_action,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.ballistics import CombatAction, default_ballistics_tables, step_ballistics
from mapgen.sim.core.explosives import ORD_C4
from mapgen.sim.core.state import (
    NO_INDEX,
    OUTCOME_ATTACK_WIN,
    STANCE_CROUCH,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimState,
)
from mapgen.sim.core.step import idle_sim_action
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix


def _tile(aid: int, cx: float, cy: float, cz: float, *, half: float = 80.0, place: str = "") -> SimArea:
    return SimArea(
        id=aid,
        center=(cx, cy, cz),
        attributes=0,
        corners=(
            (cx - half, cy - half, cz),
            (cx + half, cy - half, cz),
            (cx + half, cy + half, cz),
            (cx - half, cy + half, cz),
        ),
        place=place or f"area_{aid}",
    )


def _roof_island_simmap() -> SimMap:
    # Connected floor corridor: spawn (0) -> detour hall (1) -> objective floor (2) -> extra room (3).
    # Small 2-area disconnected roof island directly above spawn/objective: roof_a (4) <-> roof_b (5).
    areas = (
        _tile(10, 0.0, 0.0, 0.0, place="spawn"),
        _tile(11, 160.0, 180.0, 0.0, place="detour"),
        _tile(12, 320.0, 0.0, 0.0, place="obj_floor"),
        _tile(13, 480.0, 0.0, 0.0, place="back_room"),
        _tile(14, 5.0, 0.0, 120.0, place="roof_spawn_island"),
        _tile(15, 325.0, 0.0, 120.0, place="roof_obj_island"),
    )
    edges = (
        SimEdge(source=10, target=11, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=10, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=12, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=11, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=13, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=13, target=12, distance=160.0, seconds=1.0, kind="walk"),
        # Disconnected 2-area roof island with reciprocal edge.
        SimEdge(source=14, target=15, distance=320.0, seconds=1.0, kind="walk"),
        SimEdge(source=15, target=14, distance=320.0, seconds=1.0, kind="walk"),
    )
    ids = [a.id for a in areas]
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=(325.0, 0.0, 90.0), nav_areas=(12,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(10,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=((480.0, 0.0, 0.0),), nav_areas=(13,)),
        ),
    )
    return SimMap(
        map_name="test_scripted_roof_island",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [] for i in ids}),
        stages=stages,
    )


def _two_cache_simmap() -> SimMap:
    # Linear corridor with two consecutive weapon caches separated along +x.
    areas = tuple(_tile(20 + i, i * 150.0 + 75.0, 75.0, 0.0, half=75.0, place=f"cache_hall_{i}") for i in range(10))
    edges = tuple(
        edge
        for i in range(9)
        for edge in (
            SimEdge(source=20 + i, target=21 + i, distance=150.0, seconds=1.0, kind="walk"),
            SimEdge(source=21 + i, target=20 + i, distance=150.0, seconds=1.0, kind="walk"),
        )
    )
    ids = [a.id for a in areas]
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="cache", position=areas[2].center, nav_areas=(22,)),
            attacker_spawn=SimZone(name="att0", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(20,)),
            defender_spawn=SimZone(name="def0", team=TEAM_INSURGENT, spawn_points=(areas[9].center,), nav_areas=(29,)),
        ),
        SimStage(
            index=1,
            objective=SimObjective(kind="cache", position=areas[4].center, nav_areas=(24,)),
            attacker_spawn=SimZone(name="att1", team=TEAM_SECURITY, spawn_points=(areas[2].center,), nav_areas=(22,)),
            defender_spawn=SimZone(name="def1", team=TEAM_INSURGENT, spawn_points=(areas[9].center,), nav_areas=(29,)),
        ),
    )
    return SimMap(
        map_name="test_two_consecutive_caches",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [i] for i in ids}),
        stages=stages,
    )


def test_disconnected_roof_routing_with_precomputed_fallback_and_jit() -> None:
    sim_map = _roof_island_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)

    # default_scripted_params works under jax.jit and ignores the 2-area disconnected roof island.
    params_jit = jax.jit(lambda t: default_scripted_params(t, spec.rules))(spec.tables)
    assert params_jit.objective_areas is not None
    assert params_jit.objective_areas.dtype == jnp.int32
    assert int(params_jit.objective_areas[0]) == 2

    # Batched tables also produce [B, S] int32 objective_areas pointing to reachable floor area 2.
    batched_tables = spec.tables._replace(
        area_centers=jnp.broadcast_to(spec.tables.area_centers[None], (2, *spec.tables.area_centers.shape)),
        walk_dist=jnp.broadcast_to(spec.tables.walk_dist[None], (2, *spec.tables.walk_dist.shape)),
        objective_zones=jnp.broadcast_to(spec.tables.objective_zones[None], (2, *spec.tables.objective_zones.shape))
        if spec.tables.objective_zones is not None
        else None,
        spawn_zones=jnp.broadcast_to(spec.tables.spawn_zones[None], (2, *spec.tables.spawn_zones.shape))
        if spec.tables.spawn_zones is not None
        else None,
        num_areas=jnp.asarray([spec.valid_area_count, spec.valid_area_count], dtype=jnp.int32),
    )
    batched_params = default_scripted_params(batched_tables, spec.rules)
    assert batched_params.objective_areas is not None
    assert batched_params.objective_areas.shape == (2, 1)
    assert np.array_equal(np.asarray(batched_params.objective_areas), np.asarray([[2], [2]], dtype=np.int32))

    # Both precomputed objective_areas and None fallback route through detour hall (+y) rather than roof island.
    state, _ = sim_reset(jax.random.key(1), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    st = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray([[[0.0, 0.0, 0.0], [480.0, 0.0, 0.0]]], dtype=jnp.float32),
            vel=jnp.asarray([[[50.0, 50.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
            area_idx=jnp.asarray([[0, 3]], dtype=jnp.int32),
        ),
        perception=state.perception._replace(sight_matrix=jnp.zeros((1, 2, 2), dtype=jnp.bool_)),
    )
    fallback_params = ScriptedPolicyParams(
        objective_zones=spec.tables.objective_zones,
        spawn_zones=spec.tables.spawn_zones,
        attacking_team_code=jnp.float32(1.0),
        objective_areas=None,
    )
    for pol_params in (params_jit, fallback_params):
        act = scripted_sim_action(jax.random.key(2), st, spec.tables, spec.config, rules=spec.rules, params=pol_params)
        assert float(act.move.move_xy[0, 0, 1]) > 0.5


def test_two_consecutive_cache_stages_destroy_both_caches() -> None:
    sim_map = _two_cache_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, shift_to_origin=False)
    # Place the two attackers near stage 0 cache with distinct distances so they alternate throws cleanly.
    state, _ = sim_reset(jax.random.key(10), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    state = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray(
                [[[75.0, 75.0, 0.0], [105.0, 75.0, 0.0], [1425.0, 75.0, 0.0], [1425.0, 95.0, 0.0]]],
                dtype=jnp.float32,
            ),
            area_idx=jnp.asarray([[0, 0, 9, 9]], dtype=jnp.int32),
        )
    )
    params = default_scripted_params(spec.tables, spec.rules)
    key = jax.random.key(11)
    saw_stage_1 = False
    for _ in range(120):
        key, k_act, k_step = jax.random.split(key, 3)
        act = scripted_sim_action(k_act, state, spec.tables, spec.config, rules=spec.rules, params=params)
        state, _ = sim_step(k_step, state, act, spec.tables, spec.config, rules=spec.rules, max_ticks=200)
        if int(state.objectives.stage[0]) == 1:
            saw_stage_1 = True
        if int(state.objectives.outcome[0]) != 0:
            break

    assert saw_stage_1
    assert int(state.objectives.outcome[0]) == OUTCOME_ATTACK_WIN
    assert float(state.objectives.cache_health[0]) == 0.0


def test_stale_settled_c4_from_previous_stage_is_cleared_and_re_thrown() -> None:
    sim_map = _two_cache_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(20), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    # Advance manually to stage 1 (cache at x=675) with a stale settled C4 stuck back at stage 0 (x=375, dist=300).
    world_stale = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(jnp.int8(ORD_C4)),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(jnp.int16(0)),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([375.0, 75.0, 0.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.zeros((3,), dtype=jnp.float32)),
    )
    state = state._replace(
        objectives=state.objectives._replace(stage=jnp.asarray([1], dtype=jnp.int16)),
        agents=state.agents._replace(
            pos=jnp.asarray(
                [[[370.0, 75.0, 0.0], [385.0, 75.0, 0.0], [1425.0, 75.0, 0.0], [1425.0, 95.0, 0.0]]],
                dtype=jnp.float32,
            ),
            area_idx=jnp.asarray([[2, 2, 9, 9]], dtype=jnp.int32),
        ),
        world=world_stale,
    )
    params = default_scripted_params(spec.tables, spec.rules)

    # Tick 0: owner triggers remote detonate to clear the stale settled C4 without deadlocking.
    act0 = scripted_sim_action(jax.random.key(21), state, spec.tables, spec.config, rules=spec.rules, params=params)
    assert bool(act0.ordnance.detonate_c4[0, 0]) is True
    assert int(act0.ordnance.throw_kind[0, 0]) == 0
    state1, _ = sim_step(jax.random.key(22), state, act0, spec.tables, spec.config, rules=spec.rules, max_ticks=120)
    assert bool(state1.world.ordnance_active[0, 0]) is False

    # Tick 1: lane is clear, so an attacker immediately throws a fresh C4 at stage 1's cache.
    act1 = scripted_sim_action(jax.random.key(23), state1, spec.tables, spec.config, rules=spec.rules, params=params)
    assert bool(jnp.any(act1.ordnance.throw_kind[0] == ORD_C4))


def test_scripted_aim_targets_chest_from_shooter_eye_with_zero_error() -> None:
    sim_map = _two_cache_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(30), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    zero_err_params = default_scripted_params(spec.tables, spec.rules)._replace(aim_error_deg=0.0)
    sight = jnp.asarray([[[False, True], [False, False]]], dtype=jnp.bool_)

    # Crouched shooter (eye z=44) aiming at standing target chest (z=45) at 300u -> slight upward pitch.
    st_crouch = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray([[[100.0, 75.0, 0.0], [400.0, 75.0, 0.0]]], dtype=jnp.float32),
            yaw=jnp.zeros((1, 2), dtype=jnp.float32),
            pitch=jnp.zeros((1, 2), dtype=jnp.float32),
            stance=jnp.asarray([[STANCE_CROUCH, STANCE_STAND]], dtype=jnp.int8),
            motor=state.agents.motor._replace(eye_height=jnp.asarray([[44.0, 64.0]], dtype=jnp.float32)),
        ),
        perception=state.perception._replace(sight_matrix=sight),
    )
    act_crouch = scripted_sim_action(
        jax.random.key(31), st_crouch, spec.tables, spec.config, rules=spec.rules, params=zero_err_params
    )
    expected_crouch_pitch = math.degrees(math.atan2(45.0 - 44.0, 300.0))
    np.testing.assert_allclose(float(act_crouch.move.pitch_delta[0, 0]), expected_crouch_pitch, atol=1e-4)

    # Standing shooter (eye z=64) aiming at standing target chest (z=45) at 300u -> downward pitch.
    st_stand = st_crouch._replace(
        agents=st_crouch.agents._replace(
            stance=jnp.asarray([[STANCE_STAND, STANCE_STAND]], dtype=jnp.int8),
            motor=st_crouch.agents.motor._replace(eye_height=jnp.asarray([[64.0, 64.0]], dtype=jnp.float32)),
        )
    )
    act_stand = scripted_sim_action(
        jax.random.key(32), st_stand, spec.tables, spec.config, rules=spec.rules, params=zero_err_params
    )
    expected_stand_pitch = math.degrees(math.atan2(45.0 - 64.0, 300.0))
    np.testing.assert_allclose(float(act_stand.move.pitch_delta[0, 0]), expected_stand_pitch, atol=1e-4)


def test_scripted_bot_hit_rate_at_300u_under_jit_and_eager() -> None:
    sim_map = _two_cache_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    batch_size = 512
    state, _ = sim_reset(jax.random.key(40), spec.tables, spec.config, batch_size=batch_size, rules=spec.rules)
    sight = jnp.broadcast_to(jnp.asarray([[[False, True], [False, False]]], dtype=jnp.bool_), (batch_size, 2, 2))
    pos = jnp.broadcast_to(
        jnp.asarray([[[100.0, 75.0, 0.0], [400.0, 75.0, 0.0]]], dtype=jnp.float32),
        (batch_size, 2, 3),
    )
    base_state = state._replace(
        agents=state.agents._replace(
            pos=pos,
            area_idx=jnp.zeros((batch_size, 2), dtype=jnp.int32),
            vel=jnp.zeros((batch_size, 2, 3), dtype=jnp.float32),
            yaw=jnp.zeros((batch_size, 2), dtype=jnp.float32),
            pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32),
            stance=jnp.broadcast_to(jnp.asarray([[STANCE_CROUCH, STANCE_STAND]], dtype=jnp.int8), (batch_size, 2)),
            motor=state.agents.motor._replace(
                eye_height=jnp.broadcast_to(jnp.asarray([[44.0, 64.0]], dtype=jnp.float32), (batch_size, 2)),
            ),
            weapon=state.agents.weapon._replace(
                weapon_id=jnp.zeros((batch_size, 2), dtype=jnp.int32),
                ammo_in_clip=jnp.full((batch_size, 2), 30, dtype=jnp.int16),
                ammo_reserve=jnp.full((batch_size, 2), 60, dtype=jnp.int16),
                sights_up=jnp.ones((batch_size, 2), dtype=jnp.float32),
            ),
        ),
        perception=state.perception._replace(sight_matrix=sight),
    )
    tables = spec.tables._replace(weapon_tables=default_ballistics_tables())
    params = default_scripted_params(tables, spec.rules)

    def _shoot_once(
        key: jax.Array, st: SimState, pol_params: ScriptedPolicyParams
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        k_act, k_shot = jax.random.split(key)
        act = scripted_sim_action(k_act, st, tables, spec.config, rules=spec.rules, params=pol_params)
        aimed = st.agents._replace(
            yaw=st.agents.yaw + act.move.yaw_delta,
            pitch=st.agents.pitch + act.move.pitch_delta,
        )
        combat = CombatAction(
            fire=act.combat.fire,
            reload=jnp.zeros_like(act.combat.reload),
            switch_slot=act.combat.switch_slot,
            sights_up=jnp.ones_like(act.combat.sights_up),
            aim_group=act.combat.aim_group,
        )
        out = step_ballistics(k_shot, aimed, st.perception, combat, tables, spec.config)
        return out.damage_dealt[:, 0], act.move.yaw_delta[:, 0], act.move.pitch_delta[:, 0]

    jitted_shoot = jax.jit(_shoot_once)
    dmg_jit, _, _ = jitted_shoot(jax.random.key(41), base_state, params)
    hit_rate = float(jnp.mean(dmg_jit > 0.0))
    assert 0.12 <= hit_rate <= 0.30, f"unexpected crouched 300u hit rate: {hit_rate:.3f}"

    # Verify exact parity under jax.disable_jit() on a slice.
    small_state = jax.tree_util.tree_map(lambda x: x[:32], base_state)
    with jax.disable_jit():
        dmg_eager, yaw_eager, pitch_eager = _shoot_once(jax.random.key(42), small_state, params)
    dmg_small_jit, yaw_small_jit, pitch_small_jit = jitted_shoot(jax.random.key(42), small_state, params)
    np.testing.assert_allclose(np.asarray(yaw_small_jit), np.asarray(yaw_eager), atol=1e-5)
    np.testing.assert_allclose(np.asarray(pitch_small_jit), np.asarray(pitch_eager), atol=1e-5)
    np.testing.assert_allclose(np.asarray(dmg_small_jit), np.asarray(dmg_eager), atol=1e-5)

    # Zero aim error and zero weapon spread -> 100% torso/chest hit rate at 300u.
    zero_wt = default_ballistics_tables()._replace(
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    zero_tables = tables._replace(weapon_tables=zero_wt)
    zero_params = params._replace(aim_error_deg=0.0)
    det_state = small_state._replace(
        agents=small_state.agents._replace(
            weapon=small_state.agents.weapon._replace(
                spread=jnp.zeros_like(small_state.agents.weapon.spread),
            ),
        ),
    )
    k_act, k_shot = jax.random.split(jax.random.key(43))
    act_det = scripted_sim_action(k_act, det_state, zero_tables, spec.config, rules=spec.rules, params=zero_params)
    aimed_det = det_state.agents._replace(
        yaw=det_state.agents.yaw + act_det.move.yaw_delta,
        pitch=det_state.agents.pitch + act_det.move.pitch_delta,
    )
    out_det = step_ballistics(k_shot, aimed_det, det_state.perception, act_det.combat, zero_tables, spec.config)
    assert float(jnp.mean(out_det.damage_dealt[:, 0] == 45.0)) == 1.0


def test_scripted_lof_holds_fire_for_teammate_and_shotgun_clearance() -> None:
    """Scripted bots hold fire when a teammate is within 32u (64u for shotgun) of the line of fire."""
    spec = map_spec_from_simmap(_roof_island_simmap(), caps=BucketCaps(agents=4, rays=16))
    state, _ = sim_reset(jax.random.key(60), spec.tables, spec.config, batch_size=1, rules=spec.rules)

    # Agent 0 = Security shooter at (0, 0, 0), agent 1 = Insurgent target at (400, 0, 0),
    # agent 2 = Security teammate, agent 3 = inactive.
    alive = jnp.asarray([[True, True, True, False]], dtype=jnp.bool_)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT, TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8)
    sight = jnp.zeros((1, 4, 4), dtype=jnp.bool_).at[0, 0, 1].set(True)
    wt_pair = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([30, 8], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.1, 0.5], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([2.0, 2.5], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.5, 3.0], dtype=jnp.float32),
        draw_time=jnp.asarray([0.5, 0.5], dtype=jnp.float32),
        sights_time=jnp.asarray([0.2, 0.2], dtype=jnp.float32),
        base_damage=jnp.asarray([45.0, 60.0], dtype=jnp.float32),
        min_damage=jnp.asarray([20.0, 15.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([500.0, 200.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2500.0, 1000.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7], [1.0, 2.0, 0.7]], dtype=jnp.float32),
        penetration_power=jnp.asarray([100.0, 40.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([1.0, 3.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.5, 1.0], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0, 4.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.03, 0.08], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.004, 0.05], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.01, 0.02], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.08, 0.08], dtype=jnp.float32),
        suppression_increment=jnp.asarray([35.0, 35.0], dtype=jnp.float32),
        closed_bolt=jnp.asarray([True, True], dtype=jnp.bool_),
        single_round=jnp.asarray([False, True], dtype=jnp.bool_),
        is_shotgun=jnp.asarray([False, True], dtype=jnp.bool_),
    )
    tables = spec.tables._replace(weapon_tables=wt_pair)
    params = default_scripted_params(tables, spec.rules)._replace(aim_error_deg=0.0)
    act_jit = jax.jit(
        lambda st: scripted_sim_action(jax.random.key(61), st, tables, spec.config, rules=spec.rules, params=params)
    )

    def _will_fire(mate_xyz: tuple[float, float, float], *, weapon_id: int = 0, mate_alive: bool = True) -> bool:
        pos = jnp.asarray(
            [[[0.0, 0.0, 0.0], [400.0, 0.0, 0.0], list(mate_xyz), [900.0, 900.0, 0.0]]],
            dtype=jnp.float32,
        )
        cur_alive = alive.at[0, 2].set(mate_alive)
        st = state._replace(
            agents=state.agents._replace(
                pos=pos,
                yaw=jnp.zeros((1, 4), dtype=jnp.float32),
                pitch=jnp.zeros((1, 4), dtype=jnp.float32),
                alive=cur_alive,
                active_mask=alive,
                team=team,
                weapon=state.agents.weapon._replace(
                    weapon_id=jnp.full((1, 4), weapon_id, dtype=jnp.int32),
                    ammo_in_clip=jnp.full((1, 4), 8, dtype=jnp.int16),
                    ammo_reserve=jnp.full((1, 4), 30, dtype=jnp.int16),
                ),
            ),
            perception=state.perception._replace(sight_matrix=sight),
        )
        return bool(act_jit(st).combat.fire[0, 0])

    # Normal weapon (32u clearance):
    assert _will_fire((200.0, 20.0, 0.0), weapon_id=0) is False  # inside 32u clearance
    assert _will_fire((200.0, 45.0, 0.0), weapon_id=0) is True  # outside 32u clearance
    assert _will_fire((500.0, 0.0, 0.0), weapon_id=0) is True  # behind target (t > L)
    assert _will_fire((-100.0, 0.0, 0.0), weapon_id=0) is True  # behind shooter (t < 0)
    assert _will_fire((200.0, 0.0, 0.0), weapon_id=0, mate_alive=False) is True  # dead teammate ignored

    # Shotgun (64u clearance):
    assert _will_fire((200.0, 45.0, 0.0), weapon_id=1) is False  # between 32u and 64u -> held for shotgun
    assert _will_fire((200.0, 80.0, 0.0), weapon_id=1) is True  # outside 64u clearance -> fires


def test_eight_vs_eight_scripted_defenders_zero_deaths_against_passive_attackers() -> None:
    """With passive attackers over 600 ticks (30s at 20Hz), 8 scripted defenders suffer 0 deaths."""
    # Open 3-tile corridor with full visibility so defenders actively spot and shoot passive attackers.
    areas = (
        _tile(100, 120.0, 120.0, 0.0, half=120.0, place="att_spawn"),
        _tile(101, 360.0, 120.0, 0.0, half=120.0, place="mid_lane"),
        _tile(102, 600.0, 120.0, 0.0, half=120.0, place="def_spawn"),
    )
    edges = (
        SimEdge(source=100, target=101, distance=240.0, seconds=1.0, kind="walk"),
        SimEdge(source=101, target=100, distance=240.0, seconds=1.0, kind="walk"),
        SimEdge(source=101, target=102, distance=240.0, seconds=1.0, kind="walk"),
        SimEdge(source=102, target=101, distance=240.0, seconds=1.0, kind="walk"),
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_8v8_passive_attackers",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(360.0, 120.0, 0.0), nav_areas=(101,)),
                attacker_spawn=SimZone(
                    name="att",
                    team=TEAM_SECURITY,
                    spawn_points=((120.0, 120.0, 0.0),),
                    nav_areas=(100,),
                ),
                defender_spawn=SimZone(
                    name="def",
                    team=TEAM_INSURGENT,
                    spawn_points=((600.0, 120.0, 0.0),),
                    nav_areas=(102,),
                ),
            ),
        ),
    )
    spec = map_spec_from_simmap(sim_map, caps=BucketCaps(agents=16, rays=16))
    config = spec.config.__class__(
        dt=0.05,
        max_move_substeps=spec.config.max_move_substeps,
        max_bounce_substeps=spec.config.max_bounce_substeps,
        caps=spec.config.caps,
    )
    state, _ = sim_reset(jax.random.key(70), spec.tables, config, batch_size=1, rules=spec.rules)
    params = default_scripted_params(spec.tables, spec.rules)
    is_defender = state.agents.team == TEAM_INSURGENT

    def _scan_body(carry: tuple[SimState, jax.Array], _: None) -> tuple[tuple[SimState, jax.Array], jax.Array]:
        cur_state, rng = carry
        rng, k_pol, k_step = jax.random.split(rng, 3)
        scripted_act = scripted_sim_action(k_pol, cur_state, spec.tables, config, rules=spec.rules, params=params)
        passive_act = idle_sim_action(1, config.caps.agents)
        # Defenders run scripted policy; attackers remain passive (non-shooting, stationary).
        combined_act = jax.tree_util.tree_map(
            lambda d_leaf, a_leaf: (
                d_leaf
                if d_leaf is None
                else jnp.where(
                    is_defender.reshape((1, 16) + (1,) * (d_leaf.ndim - 2)),
                    d_leaf,
                    a_leaf,
                )
            ),
            scripted_act,
            passive_act,
        )
        next_state, _step_out = sim_step(
            k_step,
            cur_state,
            combined_act,
            spec.tables,
            config,
            rules=spec.rules,
            max_ticks=700,
        )
        def_fired = jnp.sum(combined_act.combat.fire & is_defender)
        return (next_state, rng), def_fired

    (final_state, _), fired_per_tick = jax.jit(lambda st, k: jax.lax.scan(_scan_body, (st, k), None, length=600))(
        state, jax.random.key(71)
    )

    # Defenders actively engaged the passive attackers, and zero defenders died.
    assert int(jnp.sum(fired_per_tick)) > 0
    assert int(jnp.sum(final_state.agents.alive[0, 8:])) == 8


def test_anchor_defender_falls_back_to_objective_route_when_post_missing_from_walk_next() -> None:
    """When compressed walk_next has no route to a spread post, anchor defenders route via the objective area."""
    # L-shaped corridor:
    # 0: attacker spawn (-1000, 0) -- far enough that 20% spawn-dist cap >= 160u spread radius
    # 1: objective (0, 0)
    # 2: spread post next to objective (160, 0) -- no direct edge from defender spawn
    # 3: detour hall (0, 240)
    # 4: defender spawn (160, 240) -- wall separates (160, 240) from (160, 0)
    areas = (
        _tile(200, -1000.0, 0.0, 0.0, half=80.0, place="att_spawn"),
        _tile(201, 0.0, 0.0, 0.0, half=80.0, place="objective"),
        _tile(202, 160.0, 0.0, 0.0, half=80.0, place="post"),
        _tile(203, 0.0, 240.0, 0.0, half=80.0, place="detour"),
        _tile(204, 160.0, 240.0, 0.0, half=80.0, place="def_spawn"),
    )
    links = ((200, 201), (201, 202), (201, 203), (203, 204))
    edges = tuple(
        edge
        for u, v in links
        for edge in (
            SimEdge(source=u, target=v, distance=240.0, seconds=1.0, kind="walk"),
            SimEdge(source=v, target=u, distance=240.0, seconds=1.0, kind="walk"),
        )
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_compressed_walk_next_anchor_fallback",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [i] for i in ids}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(0.0, 0.0, 0.0), nav_areas=(201,)),
                attacker_spawn=SimZone(
                    name="att",
                    team=TEAM_SECURITY,
                    spawn_points=((-1000.0, 0.0, 0.0),),
                    nav_areas=(200,),
                ),
                defender_spawn=SimZone(
                    name="def",
                    team=TEAM_INSURGENT,
                    spawn_points=((160.0, 240.0, 0.0),),
                    nav_areas=(204,),
                ),
            ),
        ),
    )
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, shift_to_origin=False)
    # Simulate compressed walk_next on large maps: clear non-direct multi-hop entries to post (area 2),
    # keeping direct 1-hop edges (1 -> 2) and full routes to objective (area 1).
    compressed_wn = spec.tables.walk_next.at[4, 2].set(jnp.int32(NO_INDEX)).at[3, 2].set(jnp.int32(NO_INDEX))
    tables = spec.tables._replace(walk_next=compressed_wn)
    params = default_scripted_params(tables, spec.rules)._replace(
        defender_anchor_frac=1.0,
        defender_anchor_spread_radius=160.0,
    )
    state, _ = sim_reset(jax.random.key(80), tables, spec.config, batch_size=1, rules=spec.rules)
    # Slots 0..1 = attackers at area 0; slots 2..3 = defenders at def_spawn (area 4).
    # Defender rank 1 (slot 3) gets spread post area 2 at (160, 0) (directly -y from def_spawn).
    st_at_spawn = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray(
                [[[-1000.0, 0.0, 0.0], [-1000.0, 0.0, 0.0], [160.0, 240.0, 0.0], [160.0, 240.0, 0.0]]],
                dtype=jnp.float32,
            ),
            vel=jnp.asarray(
                [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-50.0, 0.0, 0.0], [-50.0, 0.0, 0.0]]],
                dtype=jnp.float32,
            ),
            area_idx=jnp.asarray([[0, 0, 4, 4]], dtype=jnp.int32),
        ),
        perception=state.perception._replace(sight_matrix=jnp.zeros((1, 4, 4), dtype=jnp.bool_)),
    )
    act_spawn = scripted_sim_action(
        jax.random.key(81), st_at_spawn, tables, spec.config, rules=spec.rules, params=params
    )
    # Without the objective fallback, slot 3 would walk straight -y into the wall toward (160, 0).
    # With the fallback, slot 3 follows walk_next[4, 1] = 3 (detour hall at -x).
    assert float(act_spawn.move.move_xy[0, 3, 0]) < -0.5

    # Once slot 3 reaches the objective area (area 1), walk_next[1, 2] = 2 is a direct hop (+x) to the post.
    st_at_obj = st_at_spawn._replace(
        agents=st_at_spawn.agents._replace(
            pos=st_at_spawn.agents.pos.at[0, 3].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
            area_idx=st_at_spawn.agents.area_idx.at[0, 3].set(jnp.int32(1)),
        )
    )
    act_obj = scripted_sim_action(jax.random.key(82), st_at_obj, tables, spec.config, rules=spec.rules, params=params)
    assert float(act_obj.move.move_xy[0, 3, 0]) > 0.5


def test_scripted_agent_does_not_stop_on_wrong_floor_below_goal() -> None:
    """An agent directly below its goal on a lower floor keeps moving along the stair route."""
    areas = (
        _tile(300, 0.0, 0.0, 0.0, half=80.0, place="lower_under_obj"),
        _tile(301, 240.0, 0.0, 64.0, half=80.0, place="stairs"),
        _tile(302, 0.0, 0.0, 128.0, half=80.0, place="upper_obj"),
        _tile(303, -240.0, 0.0, 128.0, half=80.0, place="def_spawn"),
    )
    links = ((300, 301), (301, 302), (302, 303))
    edges = tuple(
        edge
        for u, v in links
        for edge in (
            SimEdge(source=u, target=v, distance=250.0, seconds=1.0, kind="walk"),
            SimEdge(source=v, target=u, distance=250.0, seconds=1.0, kind="walk"),
        )
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_wrong_floor_arrival",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [i] for i in ids}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(0.0, 0.0, 128.0), nav_areas=(302,)),
                attacker_spawn=SimZone(
                    name="att",
                    team=TEAM_SECURITY,
                    spawn_points=((0.0, 0.0, 0.0),),
                    nav_areas=(300,),
                ),
                defender_spawn=SimZone(
                    name="def",
                    team=TEAM_INSURGENT,
                    spawn_points=((-240.0, 0.0, 128.0),),
                    nav_areas=(303,),
                ),
            ),
        ),
    )
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    params = default_scripted_params(spec.tables, spec.rules)
    state, _ = sim_reset(jax.random.key(90), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    # Attacker stands at exact same XY (0, 0) as objective, but 128u below on ground floor (area 0).
    st = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray([[[0.0, 0.0, 0.0], [-240.0, 0.0, 128.0]]], dtype=jnp.float32),
            vel=jnp.asarray([[[50.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
            area_idx=jnp.asarray([[0, 3]], dtype=jnp.int32),
        ),
        perception=state.perception._replace(sight_matrix=jnp.zeros((1, 2, 2), dtype=jnp.bool_)),
    )
    act = scripted_sim_action(jax.random.key(91), st, spec.tables, spec.config, rules=spec.rules, params=params)
    # Must steer +x toward the stairs (area 1) rather than stopping at XY distance 0.
    assert float(act.move.move_xy[0, 0, 0]) > 0.5


def test_held_waypoint_alternating_phase_breaks_area_flip_without_backtracking() -> None:
    """During the held-waypoint phase, agents steer to a forward held waypoint center and ignore stale ones."""
    # Linear corridor along +x: 0 (x=0) -> 1 (x=160) -> 2 (x=320) -> 3 (x=480, obj).
    areas = (
        _tile(400, 0.0, 0.0, 0.0, half=80.0, place="a0"),
        _tile(401, 160.0, 0.0, 0.0, half=80.0, place="a1"),
        _tile(402, 320.0, 160.0, 0.0, half=80.0, place="a2"),
        _tile(403, 480.0, 160.0, 0.0, half=80.0, place="obj"),
    )
    links = ((400, 401), (401, 402), (402, 403))
    edges = tuple(
        edge
        for u, v in links
        for edge in (
            SimEdge(source=u, target=v, distance=226.0, seconds=1.0, kind="walk"),
            SimEdge(source=v, target=u, distance=226.0, seconds=1.0, kind="walk"),
        )
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_held_waypoint_phase",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [i] for i in ids}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(480.0, 160.0, 0.0), nav_areas=(403,)),
                attacker_spawn=SimZone(
                    name="att",
                    team=TEAM_SECURITY,
                    spawn_points=((0.0, 0.0, 0.0),),
                    nav_areas=(400,),
                ),
                defender_spawn=SimZone(
                    name="def",
                    team=TEAM_INSURGENT,
                    spawn_points=((480.0, 160.0, 0.0),),
                    nav_areas=(403,),
                ),
            ),
        ),
    )
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    params = default_scripted_params(spec.tables, spec.rules)
    state, _ = sim_reset(jax.random.key(95), spec.tables, spec.config, batch_size=1, rules=spec.rules)

    # Simulate an area-flipping walk_next entry where area 2 points back to area 1, while held waypoint is area 2.
    flip_tables = spec.tables._replace(walk_next=spec.tables.walk_next.at[2, 3].set(jnp.int32(1)))
    # Agent sits at south edge of area 2 (320, 90), away from area 2 center (320, 160).
    st_flip = state._replace(
        tick=jnp.asarray([30], dtype=jnp.int32),
        agents=state.agents._replace(
            pos=jnp.asarray([[[320.0, 90.0, 0.0], [480.0, 160.0, 0.0]]], dtype=jnp.float32),
            vel=jnp.asarray([[[0.0, 50.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
            area_idx=jnp.asarray([[2, 3]], dtype=jnp.int32),
            waypoint_area_idx=jnp.asarray([[2, 3]], dtype=jnp.int32),
        ),
        perception=state.perception._replace(sight_matrix=jnp.zeros((1, 2, 2), dtype=jnp.bool_)),
    )
    act_held = scripted_sim_action(
        jax.random.key(96), st_flip, flip_tables, spec.config, rules=spec.rules, params=params
    )
    # In the held-waypoint phase (tick=30), steer +y toward area 2 center instead of flipping to area 1.
    assert float(act_held.move.move_xy[0, 0, 1]) > 0.7

    # Stale backward held waypoint (area 0, farther from obj than area 2) is ignored even during tick=30.
    st_stale = st_flip._replace(
        agents=st_flip.agents._replace(
            waypoint_area_idx=jnp.asarray([[0, 3]], dtype=jnp.int32),
        )
    )
    act_stale = scripted_sim_action(
        jax.random.key(97), st_stale, spec.tables, spec.config, rules=spec.rules, params=params
    )
    # Follows normal forward route (+x toward area 3 at x=480) instead of backtracking to area 0 at x=0.
    assert float(act_stale.move.move_xy[0, 0, 0]) > 0.5
