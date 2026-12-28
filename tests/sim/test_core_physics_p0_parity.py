"""Focused unit tests for core movement, perception, ballistics, and weapon parity fixes."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.ballistics import (
    GROUP_CHEST,
    RELOAD_NONE,
    RELOAD_TACTICAL,
    BallisticsTables,
    CombatAction,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.explosives import ORD_FRAG, OrdnanceAction
from mapgen.sim.core.map_bridge import _build_ballistics_from_weapon_stats
from mapgen.sim.core.movement import (
    ADS_SPEED_SCALE,
    RELOAD_SPEED_SCALE,
    SLIDE_FAST_SPEED,
    WEAPON_RAISE_SECONDS,
    idle_move_action,
    step_movement,
)
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    CLOSED_DOOR_DAMAGE_SCALE,
    INTACT_CRATE_DAMAGE_SCALE,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import SimAction, sim_step
from mapgen.sim.limits import RUN_SPEED


def _make_tables(
    *,
    weapon_tables: BallisticsTables | None = None,
    caps: BucketCaps | None = None,
    sight_table: jax.Array | None = None,
    sight_bvh: SightBVH | None = None,
    door_bounds: jax.Array | None = None,
    breakable_bounds: jax.Array | None = None,
    breakable_kind: jax.Array | None = None,
) -> SimStaticTables:
    c = BucketCaps(agents=4) if caps is None else caps
    return SimStaticTables(
        area_centers=jnp.zeros((c.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((c.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((c.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((c.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((c.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((c.edges,), dtype=jnp.int16),
        walk_next=jnp.full((c.areas, c.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((c.areas, c.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(4, dtype=jnp.int32),
        num_edges=jnp.asarray(4, dtype=jnp.int32),
        num_doors=jnp.asarray(0 if door_bounds is None else int(door_bounds.shape[0]), dtype=jnp.int32),
        num_breakables=jnp.asarray(0 if breakable_bounds is None else int(breakable_bounds.shape[0]), dtype=jnp.int32),
        sight_table=sight_table,
        sight_bvh=sight_bvh,
        door_bounds=door_bounds,
        breakable_bounds=breakable_bounds,
        breakable_kind=breakable_kind,
        weapon_tables=weapon_tables,
    )


def _setup_agents(num_agents: int = 4) -> tuple[SimState, SimConfig]:
    caps = BucketCaps(agents=num_agents, doors=1, breakables=1)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    pos = jnp.zeros((1, num_agents, 3), dtype=jnp.float32)
    pos = pos.at[0, 1, 0].set(200.0)
    alive = jnp.zeros((1, num_agents), dtype=jnp.bool_).at[0, :2].set(True)
    active = jnp.array(alive, copy=True)
    team = jnp.full((1, num_agents), TEAM_INSURGENT, dtype=jnp.int8).at[0, 0].set(TEAM_SECURITY)
    weapon = state.agents.weapon._replace(
        weapon_id=jnp.zeros((1, num_agents), dtype=jnp.int32),
        ammo_in_clip=jnp.full((1, num_agents), 30, dtype=jnp.int16),
        ammo_reserve=jnp.full((1, num_agents), 90, dtype=jnp.int16),
    )
    agents = state.agents._replace(
        pos=pos,
        alive=alive,
        active_mask=active,
        team=team,
        health=jnp.full((1, num_agents), 100.0, dtype=jnp.float32),
        area_idx=jnp.zeros((1, num_agents), dtype=jnp.int32),
        weapon=weapon,
    )
    return state._replace(agents=agents), config


def _zero_combat(num_agents: int = 4) -> CombatAction:
    return CombatAction(
        fire=jnp.zeros((1, num_agents), dtype=jnp.bool_),
        reload=jnp.zeros((1, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((1, num_agents), -1, dtype=jnp.int8),
        sights_up=jnp.zeros((1, num_agents), dtype=jnp.bool_),
        aim_group=jnp.full((1, num_agents), GROUP_CHEST, dtype=jnp.int8),
    )


def test_sprint_requires_ground_forward_not_firing_not_ads_and_lowers_weapon() -> None:
    state, config = _setup_agents()
    tables = _make_tables(caps=config.caps)
    base_act = idle_move_action(1, 4)._replace(
        want_sprint=jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True),
    )

    # Forward on ground -> sprints and lowers weapon.
    fwd_act = base_act._replace(move_xy=base_act.move_xy.at[0, 0].set(jnp.asarray([1.0, 0.0], dtype=jnp.float32)))
    ag_fwd = step_movement(state.agents, fwd_act, tables, config)
    assert float(ag_fwd.motor.sprint_time[0, 0]) > 0.0
    assert float(ag_fwd.motor.weapon_ready_timer[0, 0]) >= WEAPON_RAISE_SECONDS - 1e-5

    # Backward -> cannot sprint.
    back_act = base_act._replace(move_xy=base_act.move_xy.at[0, 0].set(jnp.asarray([-1.0, 0.0], dtype=jnp.float32)))
    ag_back = step_movement(state.agents, back_act, tables, config)
    assert float(ag_back.motor.sprint_time[0, 0]) == 0.0

    # Pure sideways -> cannot sprint.
    side_act = base_act._replace(move_xy=base_act.move_xy.at[0, 0].set(jnp.asarray([0.0, 1.0], dtype=jnp.float32)))
    ag_side = step_movement(state.agents, side_act, tables, config)
    assert float(ag_side.motor.sprint_time[0, 0]) == 0.0

    # Mid-air -> cannot sprint.
    ag_air_in = state.agents._replace(
        pos=state.agents.pos.at[0, 0, 2].set(50.0),
        on_ground=state.agents.on_ground.at[0, 0].set(False),
    )
    ag_air = step_movement(ag_air_in, fwd_act, tables, config)
    assert float(ag_air.motor.sprint_time[0, 0]) == 0.0

    # Firing -> cannot sprint.
    firing_mask = jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True)
    ag_fire = step_movement(state.agents, fwd_act, tables, config, firing=firing_mask)
    assert float(ag_fire.motor.sprint_time[0, 0]) == 0.0

    # Sights up (ADS) -> cannot sprint.
    ag_ads_in = state.agents._replace(
        weapon=state.agents.weapon._replace(sights_up=state.agents.weapon.sights_up.at[0, 0].set(1.0)),
    )
    ag_ads = step_movement(ag_ads_in, fwd_act, tables, config)
    assert float(ag_ads.motor.sprint_time[0, 0]) == 0.0

    # Sliding also lowers weapon.
    ag_slide_in = state.agents._replace(
        motor=state.agents.motor._replace(
            slide_ticks=state.agents.motor.slide_ticks.at[0, 0].set(3),
            heading=state.agents.motor.heading.at[0, 0].set(jnp.asarray([1.0, 0.0], dtype=jnp.float32)),
        ),
    )
    ag_slide = step_movement(ag_slide_in, idle_move_action(1, 4), tables, config)
    assert float(ag_slide.motor.weapon_ready_timer[0, 0]) >= WEAPON_RAISE_SECONDS - 1e-5


def test_ads_and_reload_speed_penalties_except_when_sliding() -> None:
    state, config = _setup_agents()
    tables = _make_tables(caps=config.caps)
    fwd_act = idle_move_action(1, 4)._replace(
        move_xy=jnp.zeros((1, 4, 2), dtype=jnp.float32).at[0, 0].set(jnp.asarray([1.0, 0.0], dtype=jnp.float32)),
    )

    def _run_steady(ag: SimState) -> float:
        cur = ag.agents
        for _ in range(15):
            cur = step_movement(cur, fwd_act, tables, config)
        return float(jnp.linalg.norm(cur.vel[0, 0, :2]))

    # ADS active -> speed capped at 0.6 * RUN_SPEED.
    st_ads = state._replace(
        agents=state.agents._replace(
            weapon=state.agents.weapon._replace(sights_up=state.agents.weapon.sights_up.at[0, 0].set(1.0)),
        ),
    )
    ads_speed = _run_steady(st_ads)
    assert abs(ads_speed - RUN_SPEED * ADS_SPEED_SCALE) < 2.0

    # Reload active -> speed capped at 0.75 * RUN_SPEED.
    st_rel = state._replace(
        agents=state.agents._replace(
            weapon=state.agents.weapon._replace(
                reload_kind=state.agents.weapon.reload_kind.at[0, 0].set(RELOAD_TACTICAL),
            ),
        ),
    )
    rel_speed = _run_steady(st_rel)
    assert abs(rel_speed - RUN_SPEED * RELOAD_SPEED_SCALE) < 2.0

    # Sliding ignores ADS and reload speed penalties.
    ag_slide = state.agents._replace(
        vel=state.agents.vel.at[0, 0, 0].set(SLIDE_FAST_SPEED),
        motor=state.agents.motor._replace(
            slide_ticks=state.agents.motor.slide_ticks.at[0, 0].set(4),
            heading=state.agents.motor.heading.at[0, 0].set(jnp.asarray([1.0, 0.0], dtype=jnp.float32)),
        ),
        weapon=state.agents.weapon._replace(
            sights_up=state.agents.weapon.sights_up.at[0, 0].set(1.0),
            reload_kind=state.agents.weapon.reload_kind.at[0, 0].set(RELOAD_TACTICAL),
        ),
    )
    ag_slide_out = step_movement(ag_slide, idle_move_action(1, 4), tables, config)
    slide_speed = float(jnp.linalg.norm(ag_slide_out.vel[0, 0, :2]))
    assert slide_speed > RUN_SPEED


def test_sprint_slide_ladder_block_firing_and_force_sights_down() -> None:
    state, config = _setup_agents()
    cfg_no_lower = dataclasses.replace(config, enable_weapon_lowering=False)
    tables = _make_tables(weapon_tables=default_ballistics_tables(), caps=config.caps)
    key = jax.random.PRNGKey(11)

    fire_and_ads = _zero_combat()._replace(
        fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True),
        sights_up=jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True),
    )
    base_ag = state.agents._replace(
        weapon=state.agents.weapon._replace(sights_up=state.agents.weapon.sights_up.at[0, 0].set(1.0)),
    )

    # Sprinting blocks firing and forces sights down.
    ag_sprint = base_ag._replace(motor=base_ag.motor._replace(sprint_time=base_ag.motor.sprint_time.at[0, 0].set(0.2)))
    out_sprint = step_ballistics(key, ag_sprint, state.perception, fire_and_ads, tables, cfg_no_lower)
    assert not bool(out_sprint.fired[0, 0])
    assert float(out_sprint.agents.weapon.sights_up[0, 0]) < 1.0

    # Sliding blocks firing and forces sights down.
    ag_slide = base_ag._replace(motor=base_ag.motor._replace(slide_ticks=base_ag.motor.slide_ticks.at[0, 0].set(3)))
    out_slide = step_ballistics(key, ag_slide, state.perception, fire_and_ads, tables, cfg_no_lower)
    assert not bool(out_slide.fired[0, 0])
    assert float(out_slide.agents.weapon.sights_up[0, 0]) < 1.0

    # Ladder blocks firing and forces sights down.
    ag_ladder = base_ag._replace(on_ladder=base_ag.on_ladder.at[0, 0].set(True))
    out_ladder = step_ballistics(key, ag_ladder, state.perception, fire_and_ads, tables, cfg_no_lower)
    assert not bool(out_ladder.fired[0, 0])
    assert float(out_ladder.agents.weapon.sights_up[0, 0]) < 1.0

    # Draw timer forces sights down.
    ag_draw = base_ag._replace(
        weapon=base_ag.weapon._replace(draw_timer=base_ag.weapon.draw_timer.at[0, 0].set(0.5)),
    )
    out_draw = step_ballistics(key, ag_draw, state.perception, fire_and_ads, tables, cfg_no_lower)
    assert float(out_draw.agents.weapon.sights_up[0, 0]) < 1.0

    # Grenade throw busy timer forces sights down.
    ag_throw = base_ag._replace(throw_busy_timer=base_ag.throw_busy_timer.at[0, 0].set(0.4))
    out_throw = step_ballistics(key, ag_throw, state.perception, fire_and_ads, tables, cfg_no_lower)
    assert float(out_throw.agents.weapon.sights_up[0, 0]) < 1.0


def test_bullets_decoupled_from_visual_sight_and_respect_static_geometry_and_obstacles() -> None:
    state, config = _setup_agents()
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        min_damage=jnp.asarray([40.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 1.0, 1.0]], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
    )
    fire_0 = _zero_combat()._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True))
    blind_perc = state.perception._replace(sight_matrix=jnp.zeros((1, 4, 4), dtype=jnp.bool_))
    key = jax.random.PRNGKey(21)

    # 1. Open geometric LOS with sight_matrix=False (smoke / flash / darkness) still hits cleanly.
    tables_open = _make_tables(weapon_tables=wt, caps=config.caps)
    out_open = step_ballistics(key, state.agents, blind_perc, fire_0, tables_open, config)
    assert float(out_open.damage_dealt[0, 0]) == 40.0

    # 2. Closed door blocks visual sight in step_perception, yet bullets still penetrate at CLOSED_DOOR_DAMAGE_SCALE.
    door_box = jnp.asarray([[95.0, -40.0, 0.0, 105.0, 40.0, 96.0]], dtype=jnp.float32)
    tables_door = _make_tables(weapon_tables=wt, caps=config.caps, door_bounds=door_box)
    perc_door = step_perception(key, state.agents, state.perception, state.world, tables_door, config)
    assert not bool(perc_door.sight_matrix[0, 0, 1])
    out_door = step_ballistics(key, state.agents, perc_door, fire_0, tables_door, config, world=state.world)
    assert float(out_door.damage_dealt[0, 0]) == round(40.0 * CLOSED_DOOR_DAMAGE_SCALE)

    # 3. Intact crate blocks visual sight, yet bullets penetrate at INTACT_CRATE_DAMAGE_SCALE.
    crate_box = jnp.asarray([[95.0, -40.0, 0.0, 105.0, 40.0, 96.0]], dtype=jnp.float32)
    crate_kind = jnp.asarray([BREAKABLE_CRATE], dtype=jnp.int8)
    tables_crate = _make_tables(
        weapon_tables=wt,
        caps=config.caps,
        breakable_bounds=crate_box,
        breakable_kind=crate_kind,
    )
    world_crate = state.world._replace(
        breakable_hp=state.world.breakable_hp.at[0, 0].set(100.0),
    )
    perc_crate = step_perception(key, state.agents, state.perception, world_crate, tables_crate, config)
    assert not bool(perc_crate.sight_matrix[0, 0, 1])
    out_crate = step_ballistics(key, state.agents, perc_crate, fire_0, tables_crate, config, world=world_crate)
    assert float(out_crate.damage_dealt[0, 0]) == round(40.0 * INTACT_CRATE_DAMAGE_SCALE)

    # 4. Static area sight_table blocking LOS stops bullets.
    sight_tbl = jnp.eye(config.caps.areas, dtype=jnp.bool_)
    tables_area_wall = _make_tables(weapon_tables=wt, caps=config.caps, sight_table=sight_tbl)
    ag_split = state.agents._replace(area_idx=state.agents.area_idx.at[0, 1].set(1))
    out_area_wall = step_ballistics(key, ag_split, state.perception, fire_0, tables_area_wall, config)
    assert float(out_area_wall.damage_dealt[0, 0]) == 0.0

    # 5. Static 3D BVH wall between shooter and target stops bullets.
    wall_verts = np.asarray(
        [
            [100.0, -50.0, 0.0],
            [100.0, 50.0, 0.0],
            [100.0, 50.0, 128.0],
            [100.0, -50.0, 128.0],
        ],
        dtype=np.float32,
    )
    wall_faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    bvh = build_sight_bvh(wall_verts, wall_faces)
    tables_bvh_wall = _make_tables(weapon_tables=wt, caps=config.caps, sight_bvh=bvh)
    out_bvh_wall = step_ballistics(key, state.agents, state.perception, fire_0, tables_bvh_wall, config)
    assert float(out_bvh_wall.damage_dealt[0, 0]) == 0.0


def test_perception_recovers_immediately_when_exiting_smoke() -> None:
    state, config = _setup_agents()
    tables = _make_tables(caps=config.caps)
    key = jax.random.PRNGKey(31)

    # Active smoke cloud directly between agent 0 (0, 0, 0) and agent 1 (200, 0, 0).
    world_smoke = state.world._replace(
        smoke_pos=state.world.smoke_pos.at[0, 0].set(jnp.asarray([100.0, 0.0, 64.0], dtype=jnp.float32)),
        smoke_ttl=state.world.smoke_ttl.at[0, 0].set(100),
        smoke_active=state.world.smoke_active.at[0, 0].set(True),
    )
    perc_in_smoke = step_perception(key, state.agents, state.perception, world_smoke, tables, config)
    assert not bool(perc_in_smoke.sight_matrix[0, 0, 1])
    assert not bool(perc_in_smoke.held_look_ok[0, 0, 1])
    assert int(perc_in_smoke.held_look_ttl[0, 0, 1]) > 0

    # Smoke clears on the very next tick -> enemy is immediately visible with no latched blindness.
    perc_cleared = step_perception(key, state.agents, perc_in_smoke, state.world, tables, config)
    assert bool(perc_cleared.sight_matrix[0, 0, 1])
    assert bool(perc_cleared.held_look_ok[0, 0, 1])


def test_reload_sprint_default_and_throw_ladder_cancel_and_block() -> None:
    state, config = _setup_agents()
    wt = default_ballistics_tables()
    assert wt.can_reload_sprint is not None
    assert bool(wt.can_reload_sprint[0]) is True

    tables = _make_tables(weapon_tables=wt, caps=config.caps)
    key = jax.random.PRNGKey(41)
    reload_0 = _zero_combat()._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True))
    idle_c = _zero_combat()

    ag_partial = state.agents._replace(
        weapon=state.agents.weapon._replace(
            ammo_in_clip=state.agents.weapon.ammo_in_clip.at[0, 0].set(10),
        ),
    )
    ag_reloading = ag_partial._replace(
        weapon=ag_partial.weapon._replace(
            reload_kind=ag_partial.weapon.reload_kind.at[0, 0].set(RELOAD_TACTICAL),
            reload_timer=ag_partial.weapon.reload_timer.at[0, 0].set(0.5),
        ),
    )

    # will_start_throw cancels active reload and blocks starting a new reload.
    start_throw = jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True)
    out_throw_cancel = step_ballistics(
        key, ag_reloading, state.perception, idle_c, tables, config, will_start_throw=start_throw
    )
    assert int(out_throw_cancel.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    out_throw_block = step_ballistics(
        key, ag_partial, state.perception, reload_0, tables, config, will_start_throw=start_throw
    )
    assert int(out_throw_block.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    # throw_busy_timer > 0 cancels active reload and blocks starting a new reload.
    ag_busy_rel = ag_reloading._replace(throw_busy_timer=ag_reloading.throw_busy_timer.at[0, 0].set(0.3))
    out_busy_cancel = step_ballistics(key, ag_busy_rel, state.perception, idle_c, tables, config)
    assert int(out_busy_cancel.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    ag_busy_part = ag_partial._replace(throw_busy_timer=ag_partial.throw_busy_timer.at[0, 0].set(0.3))
    out_busy_block = step_ballistics(key, ag_busy_part, state.perception, reload_0, tables, config)
    assert int(out_busy_block.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    # on_ladder cancels active reload and blocks starting a new reload.
    ag_lad_rel = ag_reloading._replace(on_ladder=ag_reloading.on_ladder.at[0, 0].set(True))
    out_lad_cancel = step_ballistics(key, ag_lad_rel, state.perception, idle_c, tables, config)
    assert int(out_lad_cancel.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    ag_lad_part = ag_partial._replace(on_ladder=ag_partial.on_ladder.at[0, 0].set(True))
    out_lad_block = step_ballistics(key, ag_lad_part, state.perception, reload_0, tables, config)
    assert int(out_lad_block.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    # Full sim_step initiating a frag throw cancels active reload on the throw-start tick.
    st_throw = state._replace(
        agents=ag_reloading._replace(frag_stock=ag_reloading.frag_stock.at[0, 0].set(1)),
    )
    sim_act = SimAction(
        move=idle_move_action(1, 4),
        combat=idle_c,
        ordnance=OrdnanceAction(
            throw_kind=jnp.zeros((1, 4), dtype=jnp.int8).at[0, 0].set(ORD_FRAG),
            throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0, 0].set(400.0),
            detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
        ),
    )
    next_st, _ = sim_step(key, st_throw, sim_act, tables, config)
    assert int(next_st.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE


def test_fire_rate_remainder_carryover_preserves_550_rpm_at_10hz() -> None:
    state, config = _setup_agents()
    interval_550 = 60.0 / 550.0
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([200], dtype=jnp.int16),
        fire_interval=jnp.asarray([interval_550], dtype=jnp.float32),
    )
    tables = _make_tables(weapon_tables=wt, caps=config.caps)
    ag = state.agents._replace(
        weapon=state.agents.weapon._replace(ammo_in_clip=state.agents.weapon.ammo_in_clip.at[0, 0].set(200)),
    )
    fire_0 = _zero_combat()._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True))
    key = jax.random.PRNGKey(51)

    shots = 0
    for _ in range(120):
        out = step_ballistics(key, ag, state.perception, fire_0, tables, config)
        shots += int(bool(out.fired[0, 0]))
        ag = out.agents

    # 12.0s at 550 RPM = 110.0 rounds (old quantized behavior produced only 60 rounds).
    assert 109 <= shots <= 111

    # When not firing, fire_cooldown decays to 0 and never goes negative.
    idle_c = _zero_combat()
    for _ in range(3):
        out = step_ballistics(key, ag, state.perception, idle_c, tables, config)
        ag = out.agents
    assert float(ag.weapon.fire_cooldown[0, 0]) == 0.0


def test_map_bridge_hip_spread_matches_ads_and_zero_spread_per_shot() -> None:
    doc = {
        "ammo": {"a": {"damage": {"0": 40.0}}},
        "weapons": {
            "rifle": {
                "ammo": "a",
                "values": {
                    "clip_max": 30,
                    "rounds_per_minute": 600,
                    "ballistics/spread": [0.25, 0.25],
                },
            },
        },
    }
    wt = _build_ballistics_from_weapon_stats(doc)
    assert float(wt.spread_hip[0]) == float(wt.spread_ads[0])
    assert float(wt.spread_per_shot[0]) == 0.0
    assert wt.can_reload_sprint is not None
    assert bool(wt.can_reload_sprint[0]) is True


def test_full_crawl_cancels_active_reload_and_preserves_clip() -> None:
    state, config = _setup_agents()
    wt = default_ballistics_tables()._replace(
        reload_time_tactical=jnp.asarray([2.0], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.5], dtype=jnp.float32),
        can_reload_crawl=jnp.asarray([False], dtype=jnp.bool_),
    )
    tables = _make_tables(weapon_tables=wt, caps=config.caps)
    key = jax.random.PRNGKey(61)

    # Start a reload while prone and stationary with a partially spent magazine.
    ag = state.agents._replace(
        stance=state.agents.stance.at[0, 0].set(STANCE_PRONE),
        weapon=state.agents.weapon._replace(ammo_in_clip=state.agents.weapon.ammo_in_clip.at[0, 0].set(5)),
    )
    reload_0 = _zero_combat()._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[0, 0].set(True))
    out_start = step_ballistics(key, ag, state.perception, reload_0, tables, config)
    assert int(out_start.agents.weapon.reload_kind[0, 0]) != RELOAD_NONE

    # Entering full crawl (crawl_time >= 0.25s) cancels the active reload and leaves clip unchanged.
    ag_crawl = out_start.agents._replace(
        motor=out_start.agents.motor._replace(crawl_time=out_start.agents.motor.crawl_time.at[0, 0].set(0.30)),
    )
    out_cancel = step_ballistics(key, ag_crawl, state.perception, _zero_combat(), tables, config)
    assert int(out_cancel.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    assert float(out_cancel.agents.weapon.reload_timer[0, 0]) == 0.0
    assert int(out_cancel.agents.weapon.ammo_in_clip[0, 0]) == 5

    # When can_reload_crawl=True, full crawl does not cancel the active reload.
    wt_allow = wt._replace(can_reload_crawl=jnp.asarray([True], dtype=jnp.bool_))
    tables_allow = _make_tables(weapon_tables=wt_allow, caps=config.caps)
    out_keep = step_ballistics(key, ag_crawl, state.perception, _zero_combat(), tables_allow, config)
    assert int(out_keep.agents.weapon.reload_kind[0, 0]) != RELOAD_NONE
