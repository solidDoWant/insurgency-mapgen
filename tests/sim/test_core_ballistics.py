"""Unit tests for pure-JAX core ballistics, recoil, reload, and hit resolution."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

import mapgen.sim.core.ballistics as ballistics_mod
from mapgen.sim.core.ballistics import (
    BARREL_BLOCK_DISTANCE,
    GROUP_CHEST,
    KNIFE_COOLDOWN_SECONDS,
    KNIFE_DAMAGE_BACKSTAB,
    KNIFE_DAMAGE_BEHIND_BONUS,
    KNIFE_DAMAGE_FRONT,
    KNIFE_DRAW_TIME,
    KNIFE_HIT_CONE_HALF_DEG,
    KNIFE_REACH_LOW,
    KNIFE_REACH_STAND,
    KNIFE_THEATER_RANGE,
    KNIFE_WINDUP_SECONDS,
    NO_SPARE_RELOAD_BLOCK_SECONDS,
    PRONE_FLOOR_BLOCK_PITCH_DEG,
    RELOAD_DRY,
    RELOAD_LOW_AMMO,
    RELOAD_NONE,
    RELOAD_ROUND_FINISH,
    RELOAD_ROUND_INSERT,
    RELOAD_SECOND_CLIP,
    RELOAD_TACTICAL,
    BallisticsTables,
    CombatAction,
    CombatStepOut,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.map_bridge import (
    _build_ballistics_from_weapon_stats,
    default_game_weapon_stats_doc,
    default_game_weapon_timings_doc,
    extract_weapon_row,
)
from mapgen.sim.core.movement import CRAWL_LOWER_SECONDS
from mapgen.sim.core.sight import bake_clearance_sdf
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}


def _make_tables(
    weapon_tables: BallisticsTables | None = None,
    caps: BucketCaps | None = None,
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
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        weapon_tables=weapon_tables,
    )


def _setup_duel(
    batch_size: int = 1,
    num_agents: int = 4,
    *,
    target_team: int = TEAM_INSURGENT,
    target_pos_x: float = 200.0,
) -> tuple[SimState, SimConfig]:
    caps = BucketCaps(agents=num_agents)
    config = SimConfig(dt=0.1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(0), batch_size, caps)

    pos = jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32)
    pos = pos.at[:, 1, 0].set(target_pos_x)
    pos = pos.at[:, 2, 0].set(500.0)
    pos = pos.at[:, 2, 1].set(500.0)

    alive = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_).at[:, :2].set(True)
    # Distinct buffer so donate_argnums never sees aliased leaves.
    active = jnp.array(alive, copy=True)
    team = jnp.full((batch_size, num_agents), TEAM_INSURGENT, dtype=jnp.int8)
    team = team.at[:, 0].set(TEAM_SECURITY)
    team = team.at[:, 1].set(target_team)

    sight = jnp.zeros((batch_size, num_agents, num_agents), dtype=jnp.bool_)
    sight = sight.at[:, 0, 1].set(True).at[:, 1, 0].set(True)

    weapon = state.agents.weapon._replace(
        weapon_id=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        ammo_in_clip=jnp.full((batch_size, num_agents), 30, dtype=jnp.int16),
        ammo_reserve=jnp.full((batch_size, num_agents), 60, dtype=jnp.int16),
    )
    agents = state.agents._replace(
        pos=pos,
        alive=alive,
        active_mask=active,
        team=team,
        health=jnp.full((batch_size, num_agents), 100.0, dtype=jnp.float32),
        weapon=weapon,
    )
    perception = state.perception._replace(sight_matrix=sight)
    return state._replace(agents=agents, perception=perception), config


def _zero_action(batch_size: int, num_agents: int) -> CombatAction:
    return CombatAction(
        fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), -1, dtype=jnp.int8),
        sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        aim_group=jnp.full((batch_size, num_agents), GROUP_CHEST, dtype=jnp.int8),
    )


def test_no_import_time_jax_arrays() -> None:
    for name, value in vars(ballistics_mod).items():
        assert not isinstance(value, jax.Array), f"unexpected module-level JAX array: {name}"


def test_fire_rate_cooldown_and_ammo_countdown() -> None:
    state, config = _setup_duel()
    wt = default_ballistics_tables()._replace(fire_interval=jnp.asarray([0.25], dtype=jnp.float32))
    tables = _make_tables(wt, config.caps)
    action = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    key = jax.random.PRNGKey(1)
    # Tick 1: fires (clip 30 -> 29, cooldown 0.25).
    out1 = step_ballistics(key, state.agents, state.perception, action, tables, config)
    assert int(out1.agents.weapon.ammo_in_clip[0, 0]) == 29
    # Tick 2: cooldown 0.25 -> 0.15, blocked.
    out2 = step_ballistics(key, out1.agents, state.perception, action, tables, config)
    assert int(out2.agents.weapon.ammo_in_clip[0, 0]) == 29
    # Tick 3: cooldown 0.15 -> 0.05, blocked.
    out3 = step_ballistics(key, out2.agents, state.perception, action, tables, config)
    assert int(out3.agents.weapon.ammo_in_clip[0, 0]) == 29
    # Tick 4: cooldown 0.05 -> 0.0, fires (clip 29 -> 28).
    out4 = step_ballistics(key, out3.agents, state.perception, action, tables, config)
    assert int(out4.agents.weapon.ammo_in_clip[0, 0]) == 28


def test_tactical_and_dry_reload_completion_and_switch_cancel() -> None:
    state, config = _setup_duel()
    wt = default_ballistics_tables()._replace(
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.3], dtype=jnp.float32),
        draw_time=jnp.asarray([0.4], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    key = jax.random.PRNGKey(2)

    # Tactical reload (15 rounds left in clip, 40 in reserve).
    w_tac = state.agents.weapon._replace(
        ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(15),
        ammo_reserve=state.agents.weapon.ammo_reserve.at[:, 0].set(40),
    )
    ag_tac = state.agents._replace(weapon=w_tac)
    reload_act = _zero_action(1, 4)._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    idle_act = _zero_action(1, 4)

    r1 = step_ballistics(key, ag_tac, state.perception, reload_act, tables, config)
    assert int(r1.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL
    r2 = step_ballistics(key, r1.agents, state.perception, idle_act, tables, config)
    assert int(r2.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL
    r3 = step_ballistics(key, r2.agents, state.perception, idle_act, tables, config)
    assert int(r3.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    # Closed-bolt swap: 30-round spare + 1 chambered = 31; 14-round old mag returned alongside 10-round spare.
    assert int(r3.agents.weapon.ammo_in_clip[0, 0]) == 31
    assert int(r3.agents.weapon.ammo_reserve[0, 0]) == 24
    assert sorted(int(v) for v in np.asarray(r3.agents.weapon.spare_mags[0, 0]) if v > 0) == [10, 14]

    # Dry reload (0 left in clip, 10 in reserve) interrupted by switch to a populated secondary slot.
    w_dry = state.agents.weapon._replace(
        ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(0),
        ammo_reserve=state.agents.weapon.ammo_reserve.at[:, 0].set(10),
        other_slot_weapon_id=state.agents.weapon.other_slot_weapon_id.at[:, 0].set(0),
        other_slot_clip=state.agents.weapon.other_slot_clip.at[:, 0].set(15),
        other_slot_reserve=state.agents.weapon.other_slot_reserve.at[:, 0].set(30),
    )
    ag_dry = state.agents._replace(weapon=w_dry)
    d1 = step_ballistics(key, ag_dry, state.perception, reload_act, tables, config)
    assert int(d1.agents.weapon.reload_kind[0, 0]) == RELOAD_DRY

    switch_act = idle_act._replace(switch_slot=jnp.full((1, 4), -1, dtype=jnp.int8).at[:, 0].set(1))
    d2 = step_ballistics(key, d1.agents, state.perception, switch_act, tables, config)
    assert int(d2.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    assert int(d2.agents.weapon.slot[0, 0]) == 1
    assert np.isclose(float(d2.agents.weapon.draw_timer[0, 0]), 0.4)


def _pitch_to_z(shooter_eye_z: float, target_z: float, dist_x: float) -> float:
    """Return pitch degrees from shooter eye height to ``target_z`` at horizontal distance ``dist_x``."""
    return math.degrees(math.atan2(target_z - shooter_eye_z, dist_x))


def test_hit_kill_hitgroup_and_armour_scaling() -> None:
    state, config = _setup_duel(target_pos_x=200.0)
    base_wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        penetration_power=jnp.asarray([50.0], dtype=jnp.float32),
    )
    key = jax.random.PRNGKey(3)
    fire_mask = jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True)
    act = _zero_action(1, 4)._replace(fire=fire_mask)

    # Chest hit (aimed at z=45 from default standing eye z=64): 40 damage.
    chest_agents = state.agents._replace(
        pitch=state.agents.pitch.at[:, 0].set(_pitch_to_z(64.0, 45.0, 200.0)),
    )
    out_chest = step_ballistics(key, chest_agents, state.perception, act, _make_tables(base_wt, config.caps), config)
    assert float(out_chest.damage_dealt[0, 0]) == 40.0
    assert float(out_chest.agents.health[0, 1]) == 60.0
    assert bool(out_chest.agents.alive[0, 1]) is True

    # Headshot (aimed at standing head center z=70): 40 * 4 = 160 capped to 100 -> instant kill.
    head_agents = state.agents._replace(
        pitch=state.agents.pitch.at[:, 0].set(_pitch_to_z(64.0, 70.0, 200.0)),
    )
    out_head = step_ballistics(key, head_agents, state.perception, act, _make_tables(base_wt, config.caps), config)
    assert float(out_head.damage_dealt[0, 0]) == 100.0
    assert float(out_head.agents.health[0, 1]) == 0.0
    assert bool(out_head.agents.alive[0, 1]) is False
    assert int(out_head.kills[0, 0]) == 1
    assert int(out_head.deaths[0, 1]) == 1

    # Limb hit (aimed at legs z=15): 40 * 0.7 = 28 damage.
    limb_agents = state.agents._replace(
        pitch=state.agents.pitch.at[:, 0].set(_pitch_to_z(64.0, 15.0, 200.0)),
    )
    out_limb = step_ballistics(key, limb_agents, state.perception, act, _make_tables(base_wt, config.caps), config)
    assert float(out_limb.damage_dealt[0, 0]) == 28.0

    # Armour that stops the bullet (pen_power 50 <= loss 60).
    armour_stop_wt = base_wt._replace(armour_loss=jnp.asarray(60.0, dtype=jnp.float32))
    out_stop = step_ballistics(
        key, chest_agents, state.perception, act, _make_tables(armour_stop_wt, config.caps), config
    )
    assert float(out_stop.damage_taken[0, 1]) == 0.0

    # Armour that penetrates and halves chest damage (loss 20 < pen 50, chest mult 0.5).
    armour_pen_wt = base_wt._replace(
        armour_loss=jnp.asarray(20.0, dtype=jnp.float32),
        armour_hitgroup_mult=jnp.asarray([0.5, 1.0, 1.0], dtype=jnp.float32),
    )
    out_pen = step_ballistics(
        key, chest_agents, state.perception, act, _make_tables(armour_pen_wt, config.caps), config
    )
    assert float(out_pen.damage_taken[0, 1]) == 20.0


def test_crouched_shooter_hits_standing_torso_at_300u() -> None:
    state, config = _setup_duel(target_pos_x=300.0)
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    # Shooter crouched (default eye z=44) firing horizontally at standing target (feet z=0, eye z=64).
    agents = state.agents._replace(
        stance=state.agents.stance.at[:, 0].set(jnp.int8(STANCE_CROUCH)).at[:, 1].set(jnp.int8(STANCE_STAND)),
        pitch=jnp.zeros_like(state.agents.pitch),
    )
    act = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    out = step_ballistics(jax.random.PRNGKey(7), agents, state.perception, act, _make_tables(wt, config.caps), config)
    assert float(out.damage_dealt[0, 0]) == 40.0
    assert float(out.agents.health[0, 1]) == 60.0


def test_body_cylinder_hitgroup_bands_and_misses() -> None:
    state, config = _setup_duel(target_pos_x=300.0)
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    act = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    key = jax.random.PRNGKey(8)

    # Standing bands: head [65, 75] r=3.9, chest [51, 65] r=9.1, stomach [35, 51] r=9.5, legs [0, 35] r=7.0.
    cases = (
        # (target_z, band_radius, expected_damage)
        (74.0, 3.9, 100.0),  # top of head band -> headshot kill (capped at 100)
        (69.0, 3.9, 100.0),  # standing eye Z inside head band -> headshot kill
        (58.0, 9.1, 40.0),  # chest band
        (45.0, 9.5, 40.0),  # stomach band -> chest damage group
        (36.0, 9.5, 40.0),  # lower stomach band
        (15.0, 7.0, 28.0),  # legs band -> 0.7x
        (2.0, 7.0, 28.0),  # ankle/lower legs -> 0.7x
        (77.0, 3.9, 0.0),  # above head (standing top is 75u)
        (-2.0, 7.0, 0.0),  # below feet
    )
    for target_z, band_r, expected_dmg in cases:
        agents = state.agents._replace(
            pitch=state.agents.pitch.at[:, 0].set(_pitch_to_z(64.0, target_z, 300.0 - band_r)),
        )
        out = step_ballistics(key, agents, state.perception, act, tables, config)
        assert float(out.damage_dealt[0, 0]) == expected_dmg, f"target_z={target_z}"

    # Lateral radius checks for standing head (r=3.9): hit at y=3.0, miss at y=5.0 and y=12.0.
    head_pitch = _pitch_to_z(64.0, 70.0, 300.0)
    for offset_y, expected_dmg in ((3.0, 100.0), (5.0, 0.0), (12.0, 0.0)):
        ag = state.agents._replace(
            yaw=state.agents.yaw.at[:, 0].set(math.degrees(math.atan2(offset_y, 300.0))),
            pitch=state.agents.pitch.at[:, 0].set(head_pitch),
        )
        assert float(step_ballistics(key, ag, state.perception, act, tables, config).damage_dealt[0, 0]) == expected_dmg

    # Lateral radius checks for standing chest (r=9.1): hit at y=8.0, miss at y=10.5.
    chest_pitch = _pitch_to_z(64.0, 58.0, 300.0)
    for offset_y, expected_dmg in ((8.0, 40.0), (10.5, 0.0)):
        ag = state.agents._replace(
            yaw=state.agents.yaw.at[:, 0].set(math.degrees(math.atan2(offset_y, 300.0))),
            pitch=state.agents.pitch.at[:, 0].set(chest_pitch),
        )
        assert float(step_ballistics(key, ag, state.perception, act, tables, config).damage_dealt[0, 0]) == expected_dmg


def test_per_stance_hitbox_radii_and_height_bands() -> None:
    """Standing, crouched hipfire, crouched ADS, and prone use measured per-band radii and heights."""
    state, config = _setup_duel(target_pos_x=200.0)
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    key = jax.random.PRNGKey(12)

    def _shoot_level(
        *,
        target_stance: int,
        target_ads: bool,
        shot_z: float,
        offset_y: float,
    ) -> float:
        agents = state.agents._replace(
            pos=state.agents.pos.at[:, 0, 1].set(offset_y),
            stance=state.agents.stance.at[:, 1].set(jnp.int8(target_stance)),
            motor=state.agents.motor._replace(
                eye_height=state.agents.motor.eye_height.at[:, 0].set(shot_z),
            ),
            weapon=state.agents.weapon._replace(
                sights_up=state.agents.weapon.sights_up.at[:, 1].set(1.0 if target_ads else 0.0),
            ),
            yaw=jnp.zeros_like(state.agents.yaw),
            pitch=jnp.zeros_like(state.agents.pitch),
        )
        act = _zero_action(1, 4)._replace(
            fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True),
            sights_up=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 1].set(target_ads),
        )
        out = step_ballistics(key, agents, state.perception, act, tables, config)
        return float(out.damage_dealt[0, 0])

    # Crouched hipfire: head [39, 49] r=4.0, chest [27, 39] r=9.8, stomach [13, 27] r=11.8, legs [0, 13] r=11.0.
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=44.0, offset_y=3.5) == 100.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=44.0, offset_y=4.5) == 0.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=54.0, offset_y=0.0) == 0.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=33.0, offset_y=9.0) == 40.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=33.0, offset_y=10.5) == 0.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=20.0, offset_y=11.0) == 40.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=20.0, offset_y=12.5) == 0.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=False, shot_z=6.0, offset_y=10.0) == 28.0

    # Crouched ADS: head [52, 61] r=4.0, stretched chest [27, 52] r=9.8.
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=True, shot_z=56.0, offset_y=3.5) == 100.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=True, shot_z=56.0, offset_y=4.5) == 0.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=True, shot_z=45.0, offset_y=9.0) == 40.0
    assert _shoot_level(target_stance=STANCE_CROUCH, target_ads=True, shot_z=45.0, offset_y=10.5) == 0.0

    # Prone: head [15, 21] r=3.7, chest [7, 15] r=12.1, legs/stomach [0, 7] r=26.4.
    assert _shoot_level(target_stance=STANCE_PRONE, target_ads=False, shot_z=18.0, offset_y=3.0) == 100.0
    assert _shoot_level(target_stance=STANCE_PRONE, target_ads=False, shot_z=18.0, offset_y=4.5) == 0.0
    assert _shoot_level(target_stance=STANCE_PRONE, target_ads=False, shot_z=11.0, offset_y=11.0) == 40.0
    assert _shoot_level(target_stance=STANCE_PRONE, target_ads=False, shot_z=11.0, offset_y=13.0) == 0.0
    assert _shoot_level(target_stance=STANCE_PRONE, target_ads=False, shot_z=3.0, offset_y=25.0) == 28.0
    assert _shoot_level(target_stance=STANCE_PRONE, target_ads=False, shot_z=3.0, offset_y=28.0) == 0.0


def test_partial_cover_blocks_covered_chest_while_exposed_head_hits() -> None:
    """When a standing target's eyes peek over a 55u wall, shots to covered chest are blocked while head hits."""
    from mapgen.sim.core.bvh import build_sight_bvh  # noqa: PLC0415

    # Axis-aligned 55u wall at x in [120, 128], y in [-64, 64], z in [0, 55] between shooter (x=0) and target (x=200).
    x0, y0, z0, x1, y1, z1 = 120.0, -64.0, 0.0, 128.0, 64.0, 55.0
    verts = np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    wall_bvh = build_sight_bvh(verts, faces)

    state, config = _setup_duel(target_pos_x=200.0)
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables_wall = _make_tables(wt, config.caps)._replace(sight_bvh=wall_bvh)
    tables_open = _make_tables(wt, config.caps)
    act = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    key = jax.random.PRNGKey(13)

    # Both standing with eyes at 69u (clear eye-to-eye LOS over the 55u wall).
    base_agents = state.agents._replace(
        motor=state.agents.motor._replace(
            eye_height=jnp.full((1, 4), 69.0, dtype=jnp.float32),
        ),
    )

    # Shot aimed at covered chest/stomach (z=45u): segment crosses the 55u wall -> blocked.
    chest_agents = base_agents._replace(
        pitch=base_agents.pitch.at[:, 0].set(_pitch_to_z(69.0, 45.0, 200.0 - 9.5)),
    )
    out_chest_wall = step_ballistics(key, chest_agents, state.perception, act, tables_wall, config)
    assert bool(out_chest_wall.fired[0, 0])
    assert float(out_chest_wall.damage_dealt[0, 0]) == 0.0
    assert float(out_chest_wall.agents.health[0, 1]) == 100.0

    # Without a BVH, the same chest shot falls back cleanly and hits.
    out_chest_open = step_ballistics(key, chest_agents, state.perception, act, tables_open, config)
    assert float(out_chest_open.damage_dealt[0, 0]) == 40.0

    # Shot aimed at exposed head (z=70u): segment clears the 55u wall -> headshot kill.
    head_agents = base_agents._replace(
        pitch=base_agents.pitch.at[:, 0].set(_pitch_to_z(69.0, 70.0, 200.0 - 3.9)),
    )
    out_head_wall = step_ballistics(key, head_agents, state.perception, act, tables_wall, config)
    assert bool(out_head_wall.fired[0, 0])
    assert float(out_head_wall.damage_dealt[0, 0]) == 100.0
    assert not bool(out_head_wall.agents.alive[0, 1])


def test_crouch_reduces_recoil_compared_to_stand() -> None:
    state, config = _setup_duel()
    tables = _make_tables(default_ballistics_tables(), config.caps)
    act = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    key = jax.random.PRNGKey(9)
    stand_ag = state.agents._replace(stance=state.agents.stance.at[:, 0].set(jnp.int8(STANCE_STAND)))
    crouch_ag = state.agents._replace(stance=state.agents.stance.at[:, 0].set(jnp.int8(STANCE_CROUCH)))
    out_stand = step_ballistics(key, stand_ag, state.perception, act, tables, config)
    out_crouch = step_ballistics(key, crouch_ag, state.perception, act, tables, config)
    ratio = float(out_crouch.agents.pitch[0, 0]) / float(out_stand.agents.pitch[0, 0])
    assert np.isclose(ratio, 0.75, atol=1e-5)
    assert float(out_stand.agents.weapon.recoil_pitch[0, 0]) == 0.0
    assert float(out_crouch.agents.weapon.recoil_pitch[0, 0]) == 0.0


def test_friendly_fire_quarter_damage_and_suppression() -> None:
    state, config = _setup_duel(target_team=TEAM_SECURITY)
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    chest_pitch = _pitch_to_z(64.0, 45.0, 200.0)
    ff_agents = state.agents._replace(pitch=state.agents.pitch.at[:, 0].set(chest_pitch))
    act = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    out = step_ballistics(
        jax.random.PRNGKey(4), ff_agents, state.perception, act, _make_tables(wt, config.caps), config
    )
    assert float(out.team_damage[0, 0]) == 10.0
    assert float(out.damage_taken[0, 1]) == 10.0
    assert float(out.suppression_added[0, 1]) == 0.0

    # Enemy hit adds suppression.
    enemy_state, _ = _setup_duel(target_team=TEAM_INSURGENT)
    enemy_agents = enemy_state.agents._replace(pitch=enemy_state.agents.pitch.at[:, 0].set(chest_pitch))
    out_enemy = step_ballistics(
        jax.random.PRNGKey(4), enemy_agents, enemy_state.perception, act, _make_tables(wt, config.caps), config
    )
    assert float(out_enemy.team_damage[0, 0]) == 0.0
    assert float(out_enemy.suppression_added[0, 1]) > 0.0


def test_sights_up_reduces_recoil_and_spread() -> None:
    state, config = _setup_duel()
    tables = _make_tables(default_ballistics_tables(), config.caps)
    fire_mask = jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True)
    hip_act = _zero_action(1, 4)._replace(fire=fire_mask, sights_up=jnp.zeros((1, 4), dtype=jnp.bool_))
    ads_act = _zero_action(1, 4)._replace(fire=fire_mask, sights_up=jnp.ones((1, 4), dtype=jnp.bool_))

    key = jax.random.PRNGKey(5)
    out_hip = step_ballistics(key, state.agents, state.perception, hip_act, tables, config)
    out_ads = step_ballistics(key, state.agents, state.perception, ads_act, tables, config)

    assert float(out_ads.agents.pitch[0, 0]) < float(out_hip.agents.pitch[0, 0])
    assert float(out_ads.agents.weapon.recoil_pitch[0, 0]) == 0.0
    assert float(out_hip.agents.weapon.recoil_pitch[0, 0]) == 0.0
    assert float(out_ads.agents.weapon.spread[0, 0]) < float(out_hip.agents.weapon.spread[0, 0])


def test_jit_donate_argnums_disable_jit_parity_and_no_while_loop() -> None:
    state, config = _setup_duel(batch_size=2, num_agents=4)
    tables = _make_tables(default_ballistics_tables(), config.caps)
    action = _zero_action(2, 4)._replace(fire=jnp.zeros((2, 4), dtype=jnp.bool_).at[:, 0].set(True))
    key = jax.random.PRNGKey(6)

    jaxpr = jax.make_jaxpr(lambda k, a, p, act: step_ballistics(k, a, p, act, tables, config))(
        key, state.agents, state.perception, action
    )
    assert "while" not in str(jaxpr)

    with jax.disable_jit():
        eager = step_ballistics(key, state.agents, state.perception, action, tables, config)
    # Materialize eager outputs before donate_argnums reuses state.agents buffers.
    eager_np = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(eager)]

    jitted = jax.jit(
        lambda k, a, p, act: step_ballistics(k, a, p, act, tables, config),
        donate_argnums=(1,),
    )
    compiled = jitted(key, state.agents, state.perception, action)

    for e_leaf, c_leaf in zip(
        eager_np,
        jax.tree_util.tree_leaves(compiled),
        strict=True,
    ):
        assert np.dtype(c_leaf.dtype) not in FORBIDDEN_64BIT_DTYPES
        np.testing.assert_allclose(np.asarray(c_leaf), e_leaf, rtol=1e-5, atol=1e-5)


def test_defender_damage_and_spread_scaling_respects_attacking_team() -> None:
    # Duelists face each other across 200u: agent 0 (Security) at x=0 yaw=0, agent 1 (Insurgent) at x=200 yaw=180.
    chest_pitch = _pitch_to_z(64.0, 45.0, 200.0)
    state, config = _setup_duel(batch_size=1, num_agents=4, target_team=TEAM_INSURGENT, target_pos_x=200.0)
    agents = state.agents._replace(
        yaw=jnp.asarray([[0.0, 180.0, 0.0, 0.0]], dtype=jnp.float32),
        pitch=jnp.asarray([[chest_pitch, chest_pitch, 0.0, 0.0]], dtype=jnp.float32),
    )
    fire_both = jnp.asarray([[True, True, False, False]], dtype=jnp.bool_)
    act = _zero_action(1, 4)._replace(fire=fire_both, aim_group=jnp.full((1, 4), GROUP_CHEST, dtype=jnp.int8))

    # Damage scaling with zero spread: only the non-attacking team is scaled.
    wt_dmg = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        defender_damage_scale=jnp.asarray(0.25, dtype=jnp.float32),
    )
    tables_dmg = _make_tables(wt_dmg, config.caps)
    key = jax.random.PRNGKey(10)

    # Default attacking_team=TEAM_SECURITY -> agent 0 deals 40, agent 1 (defender) deals 10.
    out_sec_att = step_ballistics(key, agents, state.perception, act, tables_dmg, config)
    assert float(out_sec_att.damage_dealt[0, 0]) == 40.0
    assert float(out_sec_att.damage_dealt[0, 1]) == 10.0

    # Non-default attacking_team=TEAM_INSURGENT -> agent 1 deals 40, agent 0 (defender) deals 10.
    out_ins_att = step_ballistics(key, agents, state.perception, act, tables_dmg, config, attacking_team=TEAM_INSURGENT)
    assert float(out_ins_att.damage_dealt[0, 0]) == 10.0
    assert float(out_ins_att.damage_dealt[0, 1]) == 40.0

    # Spread scaling: wide batch to measure hit counts deterministically.
    b = 64
    b_state, b_config = _setup_duel(batch_size=b, num_agents=4, target_team=TEAM_INSURGENT, target_pos_x=200.0)
    b_agents = b_state.agents._replace(
        yaw=jnp.tile(jnp.asarray([[0.0, 180.0, 0.0, 0.0]], dtype=jnp.float32), (b, 1)),
        pitch=jnp.tile(jnp.asarray([[chest_pitch, chest_pitch, 0.0, 0.0]], dtype=jnp.float32), (b, 1)),
        weapon=b_state.agents.weapon._replace(
            spread=jnp.full((b, 4), 0.05, dtype=jnp.float32),
        ),
    )
    b_act = _zero_action(b, 4)._replace(
        fire=jnp.tile(fire_both, (b, 1)),
        aim_group=jnp.full((b, 4), GROUP_CHEST, dtype=jnp.int8),
    )
    base_spread_wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.05], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.05], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.0], dtype=jnp.float32),
    )
    wt_unit = base_spread_wt._replace(defender_spread_scale=jnp.asarray(1.0, dtype=jnp.float32))
    wt_wide = base_spread_wt._replace(defender_spread_scale=jnp.asarray(6.0, dtype=jnp.float32))
    k_spread = jax.random.PRNGKey(11)

    out_unit = step_ballistics(
        k_spread, b_agents, b_state.perception, b_act, _make_tables(wt_unit, b_config.caps), b_config
    )
    out_wide = step_ballistics(
        k_spread, b_agents, b_state.perception, b_act, _make_tables(wt_wide, b_config.caps), b_config
    )

    # Attacker shots remain bit-identical; defender hits drop sharply under 6x spread.
    np.testing.assert_array_equal(np.asarray(out_wide.damage_dealt[:, 0]), np.asarray(out_unit.damage_dealt[:, 0]))
    def_hits_unit = int(jnp.sum(out_unit.damage_dealt[:, 1] > 0.0))
    def_hits_wide = int(jnp.sum(out_wide.damage_dealt[:, 1] > 0.0))
    assert def_hits_wide < def_hits_unit
    # Stored weapon.spread must not be permanently inflated by defender_spread_scale.
    np.testing.assert_allclose(
        np.asarray(out_wide.agents.weapon.spread[:, 1]),
        np.asarray(out_unit.agents.weapon.spread[:, 1]),
    )

    # Reversing attacking_team=TEAM_INSURGENT flips which agent gets widened spread.
    out_wide_rev = step_ballistics(
        k_spread,
        b_agents,
        b_state.perception,
        b_act,
        _make_tables(wt_wide, b_config.caps),
        b_config,
        attacking_team=TEAM_INSURGENT,
    )
    np.testing.assert_array_equal(np.asarray(out_wide_rev.damage_dealt[:, 1]), np.asarray(out_unit.damage_dealt[:, 1]))
    att_hits_unit = int(jnp.sum(out_unit.damage_dealt[:, 0] > 0.0))
    att_hits_wide_rev = int(jnp.sum(out_wide_rev.damage_dealt[:, 0] > 0.0))
    assert att_hits_wide_rev < att_hits_unit


def test_spawn_area_friendly_fire_protection() -> None:
    """Friendly-fire bullets deal 0 damage when shooter or victim is in own spawn, 0.25x outside."""
    state, config = _setup_duel(batch_size=1, num_agents=4, target_team=TEAM_SECURITY, target_pos_x=250.0)
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        min_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    # Security (attackers) spawn at x=0 (radius 160u); Insurgent (defenders) spawn at x=2000.
    spawns = jnp.asarray([[[0.0, 0.0, 0.0], [2000.0, 0.0, 0.0]]], dtype=jnp.float32)
    tables = _make_tables(wt, config.caps)._replace(spawn_zones=spawns)

    chest_pitch = math.degrees(math.atan2(43.2 - 64.0, 250.0))
    fire_0 = _zero_action(1, 4)._replace(
        fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        aim_group=jnp.full((1, 4), GROUP_CHEST, dtype=jnp.int8),
    )
    key = jax.random.PRNGKey(77)
    step_jit = jax.jit(lambda ag: step_ballistics(key, ag, state.perception, fire_0, tables, config))

    def _with_positions(x0: float, x1: float, team1: int = TEAM_SECURITY) -> object:
        pos = state.agents.pos.at[0, 0, 0].set(x0).at[0, 1, 0].set(x1)
        team = state.agents.team.at[0, 1].set(team1)
        return state.agents._replace(
            pos=pos,
            team=team,
            yaw=jnp.zeros((1, 4), dtype=jnp.float32),
            pitch=jnp.asarray([[chest_pitch, 0.0, 0.0, 0.0]], dtype=jnp.float32),
            weapon=state.agents.weapon._replace(spread=jnp.zeros((1, 4), dtype=jnp.float32)),
        )

    # 1. Shooter inside own spawn (x=0), teammate victim outside spawn (x=250) -> 0 FF damage.
    out_shooter_in = step_jit(_with_positions(0.0, 250.0))
    assert float(out_shooter_in.damage_taken[0, 1]) == 0.0
    assert float(out_shooter_in.team_damage[0, 0]) == 0.0
    assert float(out_shooter_in.agents.health[0, 1]) == 100.0

    # 2. Shooter outside own spawn (x=-250), teammate victim inside spawn (x=0) -> 0 FF damage.
    out_victim_in = step_jit(_with_positions(-250.0, 0.0))
    assert float(out_victim_in.damage_taken[0, 1]) == 0.0
    assert float(out_victim_in.team_damage[0, 0]) == 0.0

    # 3. Both shooter (x=400) and teammate victim (x=650) outside spawn -> normal 0.25x FF damage (10.0).
    out_both_out = step_jit(_with_positions(400.0, 650.0))
    assert float(out_both_out.damage_taken[0, 1]) == 10.0
    assert float(out_both_out.team_damage[0, 0]) == 10.0
    assert float(out_both_out.agents.health[0, 1]) == 90.0

    # 4. Enemy victim inside enemy's spawn (x=2000) still takes full 1.0x damage (40.0).
    out_enemy_in = step_jit(_with_positions(1750.0, 2000.0, team1=TEAM_INSURGENT))
    assert float(out_enemy_in.damage_taken[0, 1]) == 40.0
    assert float(out_enemy_in.team_damage[0, 0]) == 0.0

    for leaf in jax.tree_util.tree_leaves(out_both_out):
        assert leaf.dtype not in FORBIDDEN_64BIT_DTYPES


def test_weapon_lowering_blocks_fire_when_lowered_or_in_prone_transition() -> None:
    state, config = _setup_duel(batch_size=1, num_agents=4)
    tables = _make_tables(default_ballistics_tables(), config.caps)
    fire_0 = _zero_action(1, 4)._replace(
        fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
    )
    key = jax.random.PRNGKey(88)

    # 1. Active weapon_ready_timer > 0 blocks firing when enable_weapon_lowering=True.
    ag_lowered = state.agents._replace(
        stance=state.agents.stance.at[:, 0].set(STANCE_PRONE),
        motor=state.agents.motor._replace(
            weapon_ready_timer=state.agents.motor.weapon_ready_timer.at[:, 0].set(0.2),
        ),
    )
    out_lowered = step_ballistics(key, ag_lowered, state.perception, fire_0, tables, config)
    assert not bool(out_lowered.fired[0, 0])
    assert int(out_lowered.agents.weapon.ammo_in_clip[0, 0]) == 30

    # With enable_weapon_lowering=False, the same agent fires normally.
    config_off = SimConfig(dt=config.dt, caps=config.caps, enable_weapon_lowering=False)
    out_off = step_ballistics(key, ag_lowered, state.perception, fire_0, tables, config_off)
    assert bool(out_off.fired[0, 0])
    assert int(out_off.agents.weapon.ammo_in_clip[0, 0]) == 29

    # 2. Transitioning into or out of prone blocks firing even if weapon_ready_timer is 0.
    ag_entering_prone = state.agents._replace(
        stance=state.agents.stance.at[:, 0].set(STANCE_PRONE),
        motor=state.agents.motor._replace(
            stance_from=state.agents.motor.stance_from.at[:, 0].set(STANCE_STAND),
            stance_timer=state.agents.motor.stance_timer.at[:, 0].set(0.3),
        ),
    )
    out_enter = step_ballistics(key, ag_entering_prone, state.perception, fire_0, tables, config)
    assert not bool(out_enter.fired[0, 0])
    assert int(out_enter.agents.weapon.ammo_in_clip[0, 0]) == 30

    ag_leaving_prone = state.agents._replace(
        stance=state.agents.stance.at[:, 0].set(STANCE_STAND),
        motor=state.agents.motor._replace(
            stance_from=state.agents.motor.stance_from.at[:, 0].set(STANCE_PRONE),
            stance_timer=state.agents.motor.stance_timer.at[:, 0].set(0.3),
        ),
    )
    out_leave = step_ballistics(key, ag_leaving_prone, state.perception, fire_0, tables, config)
    assert not bool(out_leave.fired[0, 0])
    assert int(out_leave.agents.weapon.ammo_in_clip[0, 0]) == 30

    # 3. Stationary prone agent looking level (0 deg) fires normally.
    ag_stationary_prone = state.agents._replace(
        stance=state.agents.stance.at[:, 0].set(STANCE_PRONE),
        pitch=state.agents.pitch.at[:, 0].set(0.0),
    )
    out_stat = step_ballistics(key, ag_stationary_prone, state.perception, fire_0, tables, config)
    assert bool(out_stat.fired[0, 0])
    assert int(out_stat.agents.weapon.ammo_in_clip[0, 0]) == 29


def test_prone_floor_pitch_blocks_fire_past_threshold() -> None:
    """Prone looking down 0/15/30 deg fires, while 45/89 deg is blocked by floor obstruction."""
    state, config = _setup_duel(batch_size=1, num_agents=4)
    tables = _make_tables(default_ballistics_tables(), config.caps)
    fire_0 = _zero_action(1, 4)._replace(
        fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
    )
    key = jax.random.PRNGKey(91)
    assert PRONE_FLOOR_BLOCK_PITCH_DEG == -38.0

    # Prone looking level or moderately down (0, -15, -30 deg): fires normally.
    for pitch_deg in (0.0, -15.0, -30.0):
        ag = state.agents._replace(
            stance=state.agents.stance.at[:, 0].set(STANCE_PRONE),
            pitch=state.agents.pitch.at[:, 0].set(pitch_deg),
        )
        out = step_ballistics(key, ag, state.perception, fire_0, tables, config)
        assert bool(out.fired[0, 0]), f"Expected prone pitch {pitch_deg} deg to fire"
        assert int(out.agents.weapon.ammo_in_clip[0, 0]) == 29

    # Prone looking steeply down (-45, -89 deg): blocked by barrel-floor lowering.
    for pitch_deg in (-45.0, -89.0):
        ag = state.agents._replace(
            stance=state.agents.stance.at[:, 0].set(STANCE_PRONE),
            pitch=state.agents.pitch.at[:, 0].set(pitch_deg),
        )
        out = step_ballistics(key, ag, state.perception, fire_0, tables, config)
        assert not bool(out.fired[0, 0]), f"Expected prone pitch {pitch_deg} deg to be blocked"
        assert int(out.agents.weapon.ammo_in_clip[0, 0]) == 30

    # Standing looking down -89 deg is not blocked by prone floor lowering.
    ag_stand_down = state.agents._replace(
        stance=state.agents.stance.at[:, 0].set(STANCE_STAND),
        pitch=state.agents.pitch.at[:, 0].set(-89.0),
    )
    out_stand = step_ballistics(key, ag_stand_down, state.perception, fire_0, tables, config)
    assert bool(out_stand.fired[0, 0])

    # Disabling weapon lowering bypasses prone floor block.
    config_off = SimConfig(dt=config.dt, caps=config.caps, enable_weapon_lowering=False)
    ag_prone_down = state.agents._replace(
        stance=state.agents.stance.at[:, 0].set(STANCE_PRONE),
        pitch=state.agents.pitch.at[:, 0].set(-89.0),
    )
    out_off = step_ballistics(key, ag_prone_down, state.perception, fire_0, tables, config_off)
    assert bool(out_off.fired[0, 0])


def test_barrel_wall_obstruction_blocks_fire_within_barrel_distance() -> None:
    """Looking level at a solid wall <= 20u ahead blocks firing; away or > 22u fires normally."""
    state, config = _setup_duel(batch_size=1, num_agents=4)
    assert BARREL_BLOCK_DISTANCE == 22.0

    # Walkable cells x in [0, 160), solid wall at x >= 160 (default 8u hullfield cells).
    walkable = np.ones((32, 32), dtype=np.bool_)
    walkable[20:, :] = False
    sdf = jnp.asarray(bake_clearance_sdf(walkable), dtype=jnp.float32)
    tables_sdf = _make_tables(default_ballistics_tables(), config.caps)._replace(hull_sdf_stand=sdf)
    tables_grid = _make_tables(default_ballistics_tables(), config.caps)._replace(
        hull_grid=jnp.asarray(np.where(walkable, 0.0, np.nan), dtype=jnp.float32),
    )
    fire_0 = _zero_action(1, 4)._replace(
        fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
    )
    key = jax.random.PRNGKey(92)

    for tables in (tables_sdf, tables_grid):
        # 20u from wall face (x=140, wall at x=160), facing +X (yaw=0, pitch=0): BLOCKED.
        ag_wall = state.agents._replace(
            pos=state.agents.pos.at[:, 0].set(jnp.asarray([140.0, 128.0, 0.0], dtype=jnp.float32)),
            yaw=state.agents.yaw.at[:, 0].set(0.0),
            pitch=state.agents.pitch.at[:, 0].set(0.0),
        )
        out_wall = step_ballistics(key, ag_wall, state.perception, fire_0, tables, config)
        assert not bool(out_wall.fired[0, 0])
        assert int(out_wall.agents.weapon.ammo_in_clip[0, 0]) == 30

        # Same position facing away from wall (-X, yaw=180): FIRES.
        ag_away = ag_wall._replace(yaw=state.agents.yaw.at[:, 0].set(180.0))
        out_away = step_ballistics(key, ag_away, state.perception, fire_0, tables, config)
        assert bool(out_away.fired[0, 0])

        # 26u from wall (x=134 > 22u barrel length), facing +X: FIRES.
        ag_clear = ag_wall._replace(
            pos=state.agents.pos.at[:, 0].set(jnp.asarray([134.0, 128.0, 0.0], dtype=jnp.float32)),
        )
        out_clear = step_ballistics(key, ag_clear, state.perception, fire_0, tables, config)
        assert bool(out_clear.fired[0, 0])

        # Disabling weapon lowering bypasses wall barrel block.
        config_off = SimConfig(dt=config.dt, caps=config.caps, enable_weapon_lowering=False)
        out_off = step_ballistics(key, ag_wall, state.perception, fire_0, tables, config_off)
        assert bool(out_off.fired[0, 0])

        for leaf in jax.tree_util.tree_leaves(out_wall):
            assert leaf.dtype not in FORBIDDEN_64BIT_DTYPES


def test_reload_gating_crawl_airborne_sprint_and_weapon_overrides() -> None:
    """Crawl, airborne, and sprint block reload start; sprint cancels active reload unless weapon allows it."""
    state, config = _setup_duel(batch_size=1, num_agents=4)
    base_wt = default_ballistics_tables()
    tables_default = _make_tables(base_wt, config.caps)
    reload_0 = _zero_action(1, 4)._replace(
        reload=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
    )
    idle_act = _zero_action(1, 4)
    key = jax.random.PRNGKey(95)

    # Give agent 0 a partially depleted clip with spare ammo so reload would normally start.
    ag_partial = state.agents._replace(
        weapon=state.agents.weapon._replace(
            ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(10),
        ),
    )

    # 1. Crawling (crawl_time >= CRAWL_LOWER_SECONDS or weapon_ready_timer > 0 while prone) blocks reload start.
    ag_crawl_time = ag_partial._replace(
        stance=ag_partial.stance.at[:, 0].set(STANCE_PRONE),
        motor=ag_partial.motor._replace(
            crawl_time=ag_partial.motor.crawl_time.at[:, 0].set(CRAWL_LOWER_SECONDS),
        ),
    )
    out_crawl = step_ballistics(key, ag_crawl_time, state.perception, reload_0, tables_default, config)
    assert int(out_crawl.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    ag_crawl_ready = ag_partial._replace(
        stance=ag_partial.stance.at[:, 0].set(STANCE_PRONE),
        motor=ag_partial.motor._replace(
            weapon_ready_timer=ag_partial.motor.weapon_ready_timer.at[:, 0].set(0.2),
        ),
    )
    out_crawl_ready = step_ballistics(key, ag_crawl_ready, state.perception, reload_0, tables_default, config)
    assert int(out_crawl_ready.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    tables_allow_crawl = _make_tables(
        base_wt._replace(can_reload_crawl=jnp.asarray([True], dtype=jnp.bool_)),
        config.caps,
    )
    out_crawl_ok = step_ballistics(key, ag_crawl_time, state.perception, reload_0, tables_allow_crawl, config)
    assert int(out_crawl_ok.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL

    # 2. Airborne (~on_ground) blocks reload start unless can_reload_jump=True.
    ag_air = ag_partial._replace(on_ground=ag_partial.on_ground.at[:, 0].set(False))
    out_air = step_ballistics(key, ag_air, state.perception, reload_0, tables_default, config)
    assert int(out_air.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    tables_allow_jump = _make_tables(
        base_wt._replace(can_reload_jump=jnp.asarray([True], dtype=jnp.bool_)),
        config.caps,
    )
    out_air_ok = step_ballistics(key, ag_air, state.perception, reload_0, tables_allow_jump, config)
    assert int(out_air_ok.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL

    # 3. Sprinting allows reload by default (can_reload_sprint=True); explicit False blocks and cancels it.
    ag_sprint = ag_partial._replace(
        motor=ag_partial.motor._replace(
            sprint_time=ag_partial.motor.sprint_time.at[:, 0].set(0.3),
        ),
    )
    out_sprint_start_default = step_ballistics(key, ag_sprint, state.perception, reload_0, tables_default, config)
    assert int(out_sprint_start_default.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL

    tables_block_sprint = _make_tables(
        base_wt._replace(can_reload_sprint=jnp.asarray([False], dtype=jnp.bool_)),
        config.caps,
    )
    out_sprint_start = step_ballistics(key, ag_sprint, state.perception, reload_0, tables_block_sprint, config)
    assert int(out_sprint_start.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    ag_reloading_sprint = ag_sprint._replace(
        weapon=ag_sprint.weapon._replace(
            reload_kind=ag_sprint.weapon.reload_kind.at[:, 0].set(RELOAD_TACTICAL),
            reload_timer=ag_sprint.weapon.reload_timer.at[:, 0].set(0.05),
        ),
    )
    out_cancel = step_ballistics(key, ag_reloading_sprint, state.perception, idle_act, tables_block_sprint, config)
    assert int(out_cancel.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    assert float(out_cancel.agents.weapon.reload_timer[0, 0]) == 0.0
    assert int(out_cancel.agents.weapon.ammo_in_clip[0, 0]) == 10

    out_sprint_ok = step_ballistics(key, ag_reloading_sprint, state.perception, idle_act, tables_default, config)
    assert int(out_sprint_ok.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    assert int(out_sprint_ok.agents.weapon.ammo_in_clip[0, 0]) == 31

    # 4. Weapon-stats loader reads per-weapon reload flags from theater data (sprint defaults True, crawl/jump False).
    doc = {
        "ammo": {"a": {"damage": {"0": 40.0}}},
        "weapons": {
            "w_default": {"ammo": "a", "values": {"clip_max": 30, "rounds_per_minute": 600}},
            "w_flags": {
                "ammo": "a",
                "values": {
                    "clip_max": 30,
                    "rounds_per_minute": 600,
                    "can_reload_crawl": True,
                    "can_reload_sprint": 0,
                    "can_reload_jump": True,
                },
            },
        },
    }
    loaded_wt = _build_ballistics_from_weapon_stats(doc)
    assert loaded_wt.can_reload_crawl is not None
    assert loaded_wt.can_reload_sprint is not None
    assert loaded_wt.can_reload_jump is not None
    np.testing.assert_array_equal(np.asarray(loaded_wt.can_reload_crawl), np.asarray([False, True]))
    np.testing.assert_array_equal(np.asarray(loaded_wt.can_reload_sprint), np.asarray([True, False]))
    np.testing.assert_array_equal(np.asarray(loaded_wt.can_reload_jump), np.asarray([False, True]))


def test_attacker_recoil_kicks_view_without_auto_return_or_bullet_offset() -> None:
    """Attacker shots leave along (yaw, pitch), kick view up/laterally, and never auto-return."""
    state, config = _setup_duel(target_pos_x=200.0)
    wt = default_ballistics_tables()._replace(
        fire_interval=jnp.asarray([0.05], dtype=jnp.float32),
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([15.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([3.0], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([20.0], dtype=jnp.float32),
        recoil_aim_punch=jnp.asarray([0.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    chest_pitch = _pitch_to_z(64.0, 45.0, 200.0 - 16.0)
    # Seed a large stale weapon.recoil_pitch to confirm attacker bullets ignore it.
    agents = state.agents._replace(
        yaw=state.agents.yaw.at[:, 0].set(0.0),
        pitch=state.agents.pitch.at[:, 0].set(chest_pitch),
        weapon=state.agents.weapon._replace(
            recoil_pitch=state.agents.weapon.recoil_pitch.at[:, 0].set(30.0),
            recoil_yaw=state.agents.weapon.recoil_yaw.at[:, 0].set(25.0),
        ),
    )
    fire_0 = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    idle = _zero_action(1, 4)

    # First shot leaves strictly along (yaw, pitch), hits chest, kicks view up/laterally, and zeros recoil offset.
    out1 = step_ballistics(jax.random.PRNGKey(21), agents, state.perception, fire_0, tables, config)
    assert bool(out1.fired[0, 0])
    assert float(out1.damage_dealt[0, 0]) == 40.0
    kicked_pitch = float(out1.agents.pitch[0, 0])
    kicked_yaw = float(out1.agents.yaw[0, 0])
    assert np.isclose(kicked_pitch, chest_pitch + 15.0, atol=1e-4)
    assert kicked_yaw != 0.0
    assert abs(kicked_yaw) <= 3.0
    assert float(out1.agents.weapon.recoil_pitch[0, 0]) == 0.0
    assert float(out1.agents.weapon.recoil_yaw[0, 0]) == 0.0

    # Non-firing ticks must NOT auto-return the kicked view.
    cur = out1.agents
    for i in range(5):
        out_idle = step_ballistics(jax.random.PRNGKey(30 + i), cur, state.perception, idle, tables, config)
        cur = out_idle.agents
        assert float(cur.pitch[0, 0]) == kicked_pitch
        assert float(cur.yaw[0, 0]) == kicked_yaw
        assert float(cur.weapon.recoil_pitch[0, 0]) == 0.0
        assert float(cur.weapon.recoil_yaw[0, 0]) == 0.0

    # Second shot fires along the kicked view (+15 deg up) and overshoots the target.
    out2 = step_ballistics(jax.random.PRNGKey(40), cur, state.perception, fire_0, tables, config)
    assert bool(out2.fired[0, 0])
    assert float(out2.damage_dealt[0, 0]) == 0.0
    assert np.isclose(float(out2.agents.pitch[0, 0]), kicked_pitch + 15.0, atol=1e-4)

    # View kick clamps pitch to [-89, 89] and wraps yaw into [-180, 180).
    edge_agents = agents._replace(
        pitch=agents.pitch.at[:, 0].set(85.0),
        yaw=agents.yaw.at[:, 0].set(179.5),
    )
    out_edge = step_ballistics(jax.random.PRNGKey(41), edge_agents, state.perception, fire_0, tables, config)
    assert float(out_edge.agents.pitch[0, 0]) == 89.0
    assert -180.0 <= float(out_edge.agents.yaw[0, 0]) < 180.0


def test_defender_recoil_uses_aim_punch_offset_and_recovers() -> None:
    """Stock-bot defenders keep fixed view angles, accumulate aim-punch offset on bullets, and recover."""
    state, config = _setup_duel(target_team=TEAM_INSURGENT, target_pos_x=200.0)
    wt = default_ballistics_tables()._replace(
        fire_interval=jnp.asarray([0.05], dtype=jnp.float32),
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([30.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([50.0], dtype=jnp.float32),
        recoil_aim_punch=jnp.asarray([0.5], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    chest_pitch_f32 = float(jnp.float32(_pitch_to_z(64.0, 45.0, 200.0 - 16.0)))
    # Agent 1 (Insurgent defender) faces Agent 0 (Security attacker) along -x (yaw=180).
    agents = state.agents._replace(
        yaw=jnp.asarray([[0.0, 180.0, 0.0, 0.0]], dtype=jnp.float32),
        pitch=jnp.asarray([[chest_pitch_f32, chest_pitch_f32, 0.0, 0.0]], dtype=jnp.float32),
    )
    fire_1 = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 1].set(True))
    idle = _zero_action(1, 4)

    # First shot hits cleanly; view stays fixed while aim-punch offset accumulates.
    out1 = step_ballistics(jax.random.PRNGKey(51), agents, state.perception, fire_1, tables, config)
    assert bool(out1.fired[0, 1])
    assert float(out1.damage_dealt[0, 1]) == 40.0
    assert float(out1.agents.pitch[0, 1]) == chest_pitch_f32
    assert float(out1.agents.yaw[0, 1]) == 180.0
    assert np.isclose(float(out1.agents.weapon.recoil_pitch[0, 1]), 15.0, atol=1e-4)

    # Second shot is offset upward by remaining aim punch (15 - 50*0.1 = 10 deg) and misses over head.
    out2 = step_ballistics(jax.random.PRNGKey(52), out1.agents, state.perception, fire_1, tables, config)
    assert bool(out2.fired[0, 1])
    assert float(out2.damage_dealt[0, 1]) == 0.0
    assert float(out2.agents.pitch[0, 1]) == chest_pitch_f32
    assert float(out2.agents.yaw[0, 1]) == 180.0
    assert np.isclose(float(out2.agents.weapon.recoil_pitch[0, 1]), 25.0, atol=1e-4)

    # Non-firing ticks recover weapon.recoil_pitch back to 0 without rotating defender view.
    cur = out2.agents
    for i in range(6):
        cur = step_ballistics(jax.random.PRNGKey(60 + i), cur, state.perception, idle, tables, config).agents
    assert float(cur.weapon.recoil_pitch[0, 1]) == 0.0
    assert float(cur.pitch[0, 1]) == chest_pitch_f32
    assert float(cur.yaw[0, 1]) == 180.0

    # Swapping attacking_team to TEAM_INSURGENT gives Agent 1 view-kick and Agent 0 aim-punch.
    fire_both = _zero_action(1, 4)._replace(fire=jnp.asarray([[True, True, False, False]], dtype=jnp.bool_))
    out_swapped = step_ballistics(
        jax.random.PRNGKey(70),
        agents,
        state.perception,
        fire_both,
        tables,
        config,
        attacking_team=TEAM_INSURGENT,
    )
    assert float(out_swapped.agents.pitch[0, 0]) == chest_pitch_f32
    assert np.isclose(float(out_swapped.agents.weapon.recoil_pitch[0, 0]), 15.0, atol=1e-4)
    assert np.isclose(float(out_swapped.agents.pitch[0, 1]), chest_pitch_f32 + 15.0, atol=1e-4)
    assert float(out_swapped.agents.weapon.recoil_pitch[0, 1]) == 0.0


def test_view_kick_magnitude_matches_level0recoil_curves() -> None:
    """Theater-loaded view kick applies (1 - recoil_aim_punch) and Recoil*FracByWeight curves."""
    from mapgen.sim import level0recoil  # noqa: PLC0415
    from mapgen.sim.core.map_bridge import default_game_weapon_stats_doc  # noqa: PLC0415

    doc = default_game_weapon_stats_doc()
    single_doc = {"weapons": {"weapon_m4a1": doc["weapons"]["weapon_m4a1"]}, "ammo": doc["ammo"]}
    wt = _build_ballistics_from_weapon_stats(single_doc)
    ref = level0recoil.table_of("weapon_m4a1")
    assert ref.by_weight is not None
    v_mean = float(np.mean(np.asarray(ref.vertical)))
    punch_mean = float(np.mean(np.asarray(ref.aim_punch)))

    state, config = _setup_duel()
    tables = _make_tables(wt, config.caps)
    base_agents = state.agents._replace(
        pitch=jnp.zeros_like(state.agents.pitch),
        weapon=state.agents.weapon._replace(
            weapon_id=state.agents.weapon.weapon_id.at[:, 0].set(jnp.int32(0)),
        ),
    )
    fire_0 = _zero_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    key = jax.random.PRNGKey(81)

    cases = (
        (STANCE_STAND, False, False, 0.0),
        (STANCE_CROUCH, True, False, 0.0),
        (STANCE_PRONE, False, True, 0.0),
        (STANCE_STAND, False, False, 180.0),
    )
    for stance_code, crouched, prone, speed in cases:
        ag = base_agents._replace(
            stance=base_agents.stance.at[:, 0].set(jnp.int8(stance_code)),
            vel=base_agents.vel.at[:, 0, 0].set(jnp.float32(speed)),
        )
        out = step_ballistics(key, ag, state.perception, fire_0, tables, config)
        got_kick = float(out.agents.pitch[0, 0])
        ref_scale = float(level0recoil.recoil_scale(ref.by_weight, crouched, speed, prone=prone))
        expected_kick = (1.0 - punch_mean) * v_mean * ref_scale
        assert np.isclose(got_kick, expected_kick, rtol=1e-4, atol=1e-4), (
            f"stance={stance_code} speed={speed}: got={got_kick} expected={expected_kick}"
        )

    # Crouched ADS kick on M4A1 is ~0.5 deg per round (not raw 2.7-4.0 deg).
    crouch_ads_ag = base_agents._replace(
        stance=base_agents.stance.at[:, 0].set(jnp.int8(STANCE_CROUCH)),
        weapon=base_agents.weapon._replace(
            sights_up=base_agents.weapon.sights_up.at[:, 0].set(jnp.float32(1.0)),
        ),
    )
    ads_fire_0 = fire_0._replace(sights_up=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    out_crouch_ads = step_ballistics(key, crouch_ads_ag, state.perception, ads_fire_0, tables, config)
    crouch_ads_kick = float(out_crouch_ads.agents.pitch[0, 0])
    assert 0.35 <= crouch_ads_kick <= 0.70


def test_sights_lower_during_reload_crawl_and_stance_change_and_raise_after() -> None:
    state, config = _setup_duel(batch_size=1, num_agents=4)
    wt = default_ballistics_tables()._replace(
        sights_time=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    key = jax.random.PRNGKey(41)

    hold_sights = _zero_action(1, 4)._replace(sights_up=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    start_reload_act = hold_sights._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    aimed_agents = state.agents._replace(
        weapon=state.agents.weapon._replace(
            ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(jnp.int16(10)),
            sights_up=state.agents.weapon.sights_up.at[:, 0].set(jnp.float32(1.0)),
        ),
    )

    # 1. Reload lowers sights while active, then raises them again once reload finishes.
    r1 = step_ballistics(key, aimed_agents, state.perception, start_reload_act, tables, config)
    assert float(r1.agents.weapon.reload_timer[0, 0]) > 0.0
    assert np.isclose(float(r1.agents.weapon.sights_up[0, 0]), 0.5, atol=1e-5)

    r2 = step_ballistics(key, r1.agents, state.perception, hold_sights, tables, config)
    assert float(r2.agents.weapon.reload_timer[0, 0]) > 0.0
    assert np.isclose(float(r2.agents.weapon.sights_up[0, 0]), 0.0, atol=1e-5)

    r3 = step_ballistics(key, r2.agents, state.perception, hold_sights, tables, config)
    assert float(r3.agents.weapon.reload_timer[0, 0]) == 0.0
    assert np.isclose(float(r3.agents.weapon.sights_up[0, 0]), 0.5, atol=1e-5)

    r4 = step_ballistics(key, r3.agents, state.perception, hold_sights, tables, config)
    assert np.isclose(float(r4.agents.weapon.sights_up[0, 0]), 1.0, atol=1e-5)

    # 2. Crawling lowers sights while prone crawl is active, then raises them once stopped.
    crawl_agents = aimed_agents._replace(
        stance=aimed_agents.stance.at[:, 0].set(jnp.int8(STANCE_PRONE)),
        motor=aimed_agents.motor._replace(
            crawl_time=aimed_agents.motor.crawl_time.at[:, 0].set(jnp.float32(CRAWL_LOWER_SECONDS)),
        ),
    )
    c1 = step_ballistics(key, crawl_agents, state.perception, hold_sights, tables, config)
    assert np.isclose(float(c1.agents.weapon.sights_up[0, 0]), 0.5, atol=1e-5)
    c2 = step_ballistics(key, c1.agents, state.perception, hold_sights, tables, config)
    assert np.isclose(float(c2.agents.weapon.sights_up[0, 0]), 0.0, atol=1e-5)

    stopped_crawl = c2.agents._replace(
        motor=c2.agents.motor._replace(
            crawl_time=jnp.zeros_like(c2.agents.motor.crawl_time),
            weapon_ready_timer=jnp.zeros_like(c2.agents.motor.weapon_ready_timer),
        ),
    )
    c3 = step_ballistics(key, stopped_crawl, state.perception, hold_sights, tables, config)
    assert np.isclose(float(c3.agents.weapon.sights_up[0, 0]), 0.5, atol=1e-5)
    c4 = step_ballistics(key, c3.agents, state.perception, hold_sights, tables, config)
    assert np.isclose(float(c4.agents.weapon.sights_up[0, 0]), 1.0, atol=1e-5)

    # 3. Stance change lowers sights while stance_timer > 0, then raises them once finished.
    stance_agents = aimed_agents._replace(
        motor=aimed_agents.motor._replace(
            stance_timer=aimed_agents.motor.stance_timer.at[:, 0].set(jnp.float32(0.2)),
        ),
    )
    s1 = step_ballistics(key, stance_agents, state.perception, hold_sights, tables, config)
    assert np.isclose(float(s1.agents.weapon.sights_up[0, 0]), 0.5, atol=1e-5)
    s2 = step_ballistics(key, s1.agents, state.perception, hold_sights, tables, config)
    assert np.isclose(float(s2.agents.weapon.sights_up[0, 0]), 0.0, atol=1e-5)

    stance_done = s2.agents._replace(
        motor=s2.agents.motor._replace(stance_timer=jnp.zeros_like(s2.agents.motor.stance_timer)),
    )
    s3 = step_ballistics(key, stance_done, state.perception, hold_sights, tables, config)
    assert np.isclose(float(s3.agents.weapon.sights_up[0, 0]), 0.5, atol=1e-5)
    s4 = step_ballistics(key, s3.agents, state.perception, hold_sights, tables, config)
    assert np.isclose(float(s4.agents.weapon.sights_up[0, 0]), 1.0, atol=1e-5)

    # 4. JIT/eager parity across reload, crawl, and stance-change lowering.
    jitted_step = jax.jit(lambda k, a, p, act: step_ballistics(k, a, p, act, tables, config))
    for test_agents, test_act in (
        (aimed_agents, start_reload_act),
        (crawl_agents, hold_sights),
        (stance_agents, hold_sights),
    ):
        with jax.disable_jit():
            eager_out = step_ballistics(key, test_agents, state.perception, test_act, tables, config)
        jit_out = jitted_step(key, test_agents, state.perception, test_act)
        for e_leaf, j_leaf in zip(
            jax.tree_util.tree_leaves(eager_out),
            jax.tree_util.tree_leaves(jit_out),
            strict=True,
        ):
            assert np.dtype(j_leaf.dtype) not in FORBIDDEN_64BIT_DTYPES
            np.testing.assert_allclose(np.asarray(j_leaf), np.asarray(e_leaf), rtol=1e-5, atol=1e-5)


def _make_melee_duel(
    *,
    dist: float = 50.0,
    attacker_yaw: float = 0.0,
    attacker_pitch: float = 0.0,
    victim_yaw: float = 180.0,
    attacker_stance: int = STANCE_STAND,
    victim_stance: int = STANCE_STAND,
    same_team: bool = False,
    armour_loss: float = 0.0,
    armour_pen_damage_scale: float = 1.0,
    dt: float = 0.1,
) -> tuple[SimState, SimStaticTables, SimConfig]:
    """Build a 2-agent melee test scene with agent 0 holding knife ready to strike agent 1."""
    caps = BucketCaps(agents=2)
    config = SimConfig(dt=dt, caps=caps, enable_weapon_lowering=True, enable_sights=True)
    wt = default_ballistics_tables()._replace(
        armour_loss=jnp.asarray(armour_loss, dtype=jnp.float32),
        armour_hitgroup_mult=jnp.asarray([0.1, 0.1, 0.1], dtype=jnp.float32),
        armour_pen_damage_scale=jnp.asarray(armour_pen_damage_scale, dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[0.5, 4.0, 0.25]], dtype=jnp.float32),
    )
    tables = _make_tables(wt, caps)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    v_team = TEAM_SECURITY if same_team else TEAM_INSURGENT
    agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [dist, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[attacker_yaw, victim_yaw]], dtype=jnp.float32),
        pitch=jnp.asarray([[attacker_pitch, 0.0]], dtype=jnp.float32),
        stance=jnp.asarray([[attacker_stance, victim_stance]], dtype=jnp.int8),
        team=jnp.asarray([[TEAM_SECURITY, v_team]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.asarray([[WEAPON_SLOT_KNIFE, 0]], dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            other_slot_weapon_id=jnp.asarray([[0, -1]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[30, 30]], dtype=jnp.int16),
            other_slot_clip=jnp.asarray([[15, 0]], dtype=jnp.int16),
        ),
    )
    perc = state.perception._replace(sight_matrix=jnp.ones((1, 2, 2), dtype=jnp.bool_))
    return state._replace(agents=agents, perception=perc), tables, config


def test_knife_melee_constants_windup_cooldown_and_air_swing() -> None:
    """Verify theater-backed knife damage/range, live-measured windup/cooldown timings, and air-swing cooldown."""
    assert KNIFE_THEATER_RANGE == 75.0
    assert KNIFE_DAMAGE_FRONT == 60.0
    assert KNIFE_DAMAGE_BEHIND_BONUS == 200.0
    assert KNIFE_DAMAGE_BACKSTAB == 260.0
    assert KNIFE_WINDUP_SECONDS == 0.19
    assert KNIFE_COOLDOWN_SECONDS == 0.875
    assert KNIFE_REACH_STAND == 79.0
    assert KNIFE_REACH_LOW == 85.0
    assert KNIFE_HIT_CONE_HALF_DEG == 40.0
    assert KNIFE_DRAW_TIME == 1.10

    state, tables, config = _make_melee_duel(dist=50.0, victim_yaw=180.0, dt=0.1)
    fire_0 = _zero_action(1, 2)._replace(fire=jnp.asarray([[True, False]], dtype=jnp.bool_))
    idle = _zero_action(1, 2)
    key = jax.random.PRNGKey(101)

    # Tick 0: press fire -> starts 0.19s windup and 0.875s cooldown, does NOT hit yet.
    out0 = step_ballistics(key, state.agents, state.perception, fire_0, tables, config)
    assert float(out0.damage_dealt[0, 0]) == 0.0
    assert not bool(out0.fired[0, 0])  # knife does not trigger gunshot fired flag
    assert np.isclose(float(out0.agents.weapon.swing_timer[0, 0]), 0.19, atol=1e-5)
    assert np.isclose(float(out0.agents.weapon.melee_cooldown[0, 0]), 0.875, atol=1e-5)
    assert float(out0.agents.weapon.fire_cooldown[0, 0]) == 0.0

    # Tick 1 (0.1s): 0.09s windup remaining -> still no hit.
    out1 = step_ballistics(key, out0.agents, state.perception, idle, tables, config)
    assert float(out1.damage_dealt[0, 0]) == 0.0
    assert np.isclose(float(out1.agents.weapon.swing_timer[0, 0]), 0.09, atol=1e-5)

    # Tick 2 (0.2s): windup completes -> front strike lands for 60 damage, leaving 40 HP.
    out2 = step_ballistics(key, out1.agents, state.perception, idle, tables, config)
    assert float(out2.damage_dealt[0, 0]) == 60.0
    assert float(out2.agents.health[0, 1]) == 40.0
    assert float(out2.agents.weapon.swing_timer[0, 0]) == 0.0
    assert float(out2.agents.weapon.melee_cooldown[0, 0]) > 0.6

    # Trying to swing again during cooldown is blocked until 0.875s elapses (tick 9 at dt=0.1).
    cur = out2.agents
    for tick in range(3, 9):
        step_out = step_ballistics(key, cur, state.perception, fire_0, tables, config)
        assert float(step_out.agents.weapon.swing_timer[0, 0]) == 0.0, f"unexpected swing at tick {tick}"
        cur = step_out.agents
    # Tick 9: cooldown reached 0 -> new swing starts!
    out9 = step_ballistics(key, cur, state.perception, fire_0, tables, config)
    assert np.isclose(float(out9.agents.weapon.swing_timer[0, 0]), 0.19, atol=1e-5)

    # Swinging at air (target out of reach at 200u) still plays full windup & cooldown.
    air_state, air_tables, air_cfg = _make_melee_duel(dist=200.0, dt=0.1)
    air0 = step_ballistics(key, air_state.agents, air_state.perception, fire_0, air_tables, air_cfg)
    assert np.isclose(float(air0.agents.weapon.swing_timer[0, 0]), 0.19, atol=1e-5)
    assert np.isclose(float(air0.agents.weapon.melee_cooldown[0, 0]), 0.875, atol=1e-5)
    air1 = step_ballistics(key, air0.agents, air_state.perception, idle, air_tables, air_cfg)
    air2 = step_ballistics(key, air1.agents, air_state.perception, idle, air_tables, air_cfg)
    assert float(air2.damage_dealt[0, 0]) == 0.0
    assert float(air2.agents.weapon.swing_timer[0, 0]) == 0.0
    assert float(air2.agents.weapon.melee_cooldown[0, 0]) > 0.6


def test_knife_melee_backstab_armor_immunity_friendly_fire_reach_cone_and_prone() -> None:
    """Verify 260 backstab, armor/hitgroup immunity, 0.25x FF (15/65), 79u/85u reach, 40deg cone, and prone strike."""
    key = jax.random.PRNGKey(202)
    fire_0 = _zero_action(1, 2)._replace(fire=jnp.asarray([[True, False]], dtype=jnp.bool_))
    idle = _zero_action(1, 2)

    def _run_strike(state: SimState, tables: SimStaticTables, config: SimConfig) -> CombatStepOut:
        o0 = step_ballistics(key, state.agents, state.perception, fire_0, tables, config)
        o1 = step_ballistics(key, o0.agents, state.perception, idle, tables, config)
        return step_ballistics(key, o1.agents, state.perception, idle, tables, config)

    # 1. Backstab (victim facing away: yaw=0 along +x, attacker->victim is +x -> dot > 0) = instant kill (260 -> 100).
    # Even with impenetrable heavy armor (armour_loss=999, pen_damage_scale=0.0) & hitgroup_mult!
    back_s, back_t, back_c = _make_melee_duel(dist=50.0, victim_yaw=0.0, armour_loss=999.0, armour_pen_damage_scale=0.0)
    back_out = _run_strike(back_s, back_t, back_c)
    assert float(back_out.damage_dealt[0, 0]) == 100.0
    assert not bool(back_out.agents.alive[0, 1])
    assert int(back_out.kills[0, 0]) == 1

    # 2. Front hit with heavy armor still deals exact 60 damage (ignores armor & hitgroup multipliers).
    front_s, front_t, front_c = _make_melee_duel(
        dist=50.0, victim_yaw=180.0, armour_loss=999.0, armour_pen_damage_scale=0.0
    )
    front_out = _run_strike(front_s, front_t, front_c)
    assert float(front_out.damage_dealt[0, 0]) == 60.0
    assert float(front_out.agents.health[0, 1]) == 40.0

    # 3. Friendly fire: 0.25x -> 15 front, 65 backstab (proves exact 260.0 backstab raw damage!).
    ff_front_out = _run_strike(*_make_melee_duel(dist=50.0, victim_yaw=180.0, same_team=True))
    assert float(ff_front_out.team_damage[0, 0]) == 15.0
    assert float(ff_front_out.damage_dealt[0, 0]) == 0.0
    assert float(ff_front_out.agents.health[0, 1]) == 85.0

    ff_back_out = _run_strike(*_make_melee_duel(dist=50.0, victim_yaw=0.0, same_team=True))
    assert float(ff_back_out.team_damage[0, 0]) == 65.0
    assert float(ff_back_out.agents.health[0, 1]) == 35.0

    # 4. Reach: 79.0u standing, 91.0u crouched-on-standing, 85.0u prone.
    assert float(_run_strike(*_make_melee_duel(dist=78.5, attacker_stance=STANCE_STAND)).damage_dealt[0, 0]) == 60.0
    assert float(_run_strike(*_make_melee_duel(dist=79.5, attacker_stance=STANCE_STAND)).damage_dealt[0, 0]) == 0.0
    assert float(_run_strike(*_make_melee_duel(dist=90.5, attacker_stance=STANCE_CROUCH)).damage_dealt[0, 0]) == 60.0
    assert float(_run_strike(*_make_melee_duel(dist=91.5, attacker_stance=STANCE_CROUCH)).damage_dealt[0, 0]) == 0.0
    assert float(_run_strike(*_make_melee_duel(dist=84.5, attacker_stance=STANCE_PRONE)).damage_dealt[0, 0]) == 60.0
    assert float(_run_strike(*_make_melee_duel(dist=85.5, attacker_stance=STANCE_PRONE)).damage_dealt[0, 0]) == 0.0

    # 5. Hit cone: 40 deg half-angle around attacker view direction (hits at 39 deg, misses at 41 deg).
    assert float(_run_strike(*_make_melee_duel(dist=50.0, attacker_yaw=39.0)).damage_dealt[0, 0]) == 60.0
    assert float(_run_strike(*_make_melee_duel(dist=50.0, attacker_yaw=41.0)).damage_dealt[0, 0]) == 0.0

    # 6. Prone bot CAN strike with knife even when looking down past PRONE_FLOOR_BLOCK_PITCH_DEG!
    prone_out = _run_strike(*_make_melee_duel(dist=50.0, attacker_stance=STANCE_PRONE, attacker_pitch=-20.0))
    assert float(prone_out.damage_dealt[0, 0]) == 60.0


def test_knife_silent_throw_gating_doors_and_no_melee_kit() -> None:
    """Knife strikes stay silent after gun swap, ignore knife order during throw, and respect doors/has_melee."""
    state, tables, config = _make_melee_duel(dist=50.0, dt=0.1)
    key = jax.random.PRNGKey(304)

    # 1. Knife strike sets melee_cooldown (NOT fire_cooldown), so gun swap never triggers flash/sound.
    fire_0 = _zero_action(1, 2)._replace(fire=jnp.asarray([[True, False]], dtype=jnp.bool_))
    o_swing = step_ballistics(key, state.agents, state.perception, fire_0, tables, config)
    assert float(o_swing.agents.weapon.melee_cooldown[0, 0]) > 0.0
    assert float(o_swing.agents.weapon.fire_cooldown[0, 0]) == 0.0
    to_pri = _zero_action(1, 2)._replace(switch_slot=jnp.asarray([[0, -1]], dtype=jnp.int8))
    o_back = step_ballistics(key, o_swing.agents, state.perception, to_pri, tables, config)
    assert int(o_back.agents.weapon.slot[0, 0]) == 0
    assert float(o_back.agents.weapon.fire_cooldown[0, 0]) == 0.0

    # 2. Knife order during throw_busy_timer > 0 is ignored (not latched).
    ag_throwing = state.agents._replace(
        throw_busy_timer=jnp.asarray([[0.5, 0.0]], dtype=jnp.float32),
        weapon=state.agents.weapon._replace(slot=jnp.asarray([[0, 0]], dtype=jnp.int8)),
    )
    to_knife = _zero_action(1, 2)._replace(switch_slot=jnp.asarray([[WEAPON_SLOT_KNIFE, -1]], dtype=jnp.int8))
    o_busy = step_ballistics(key, ag_throwing, state.perception, to_knife, tables, config)
    assert int(o_busy.agents.weapon.slot[0, 0]) == 0

    # 3. Kit with has_melee=False cannot switch to knife.
    no_melee_wt = default_ballistics_tables()._replace(has_melee=jnp.asarray(False, dtype=jnp.bool_))
    no_melee_tables = tables._replace(weapon_tables=no_melee_wt)
    ag_pri = state.agents._replace(weapon=state.agents.weapon._replace(slot=jnp.asarray([[0, 0]], dtype=jnp.int8)))
    o_no_melee = step_ballistics(key, ag_pri, state.perception, to_knife, no_melee_tables, config)
    assert int(o_no_melee.agents.weapon.slot[0, 0]) == 0

    # 4. Closed door between attacker and victim blocks knife strike; open door allows it.
    door_bounds = jnp.asarray([[[20.0, -20.0, 0.0, 30.0, 20.0, 100.0]]], dtype=jnp.float32)
    tables_door = tables._replace(door_bounds=door_bounds, num_doors=jnp.int32(1))
    world_closed = state.world._replace(door_open=jnp.zeros((1, 1), dtype=jnp.bool_))
    world_open = state.world._replace(door_open=jnp.ones((1, 1), dtype=jnp.bool_))
    ag_ready = state.agents._replace(weapon=state.agents.weapon._replace(swing_timer=jnp.asarray([[0.05, 0.0]])))
    o_closed = step_ballistics(
        key, ag_ready, state.perception, _zero_action(1, 2), tables_door, config, world=world_closed
    )
    o_open = step_ballistics(key, ag_ready, state.perception, _zero_action(1, 2), tables_door, config, world=world_open)
    assert float(o_closed.damage_dealt[0, 0]) == 0.0
    assert float(o_open.damage_dealt[0, 0]) == 60.0


def test_knife_slot_switch_draw_delay_and_gun_preservation() -> None:
    """Switching gun <-> knife incurs 1.10s draw delay and preserves both primary and secondary ammo."""
    state, tables, config = _make_melee_duel(dist=50.0, dt=0.1)
    # Start on primary (slot 0) with clip=30, secondary (slot 1) with clip=15.
    ag0 = state.agents._replace(
        weapon=state.agents.weapon._replace(
            slot=jnp.asarray([[0, 0]], dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            other_slot_weapon_id=jnp.asarray([[0, -1]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[30, 30]], dtype=jnp.int16),
            other_slot_clip=jnp.asarray([[15, 0]], dtype=jnp.int16),
        ),
    )
    key = jax.random.PRNGKey(303)
    to_knife = _zero_action(1, 2)._replace(switch_slot=jnp.asarray([[WEAPON_SLOT_KNIFE, -1]], dtype=jnp.int8))
    to_sec = _zero_action(1, 2)._replace(switch_slot=jnp.asarray([[1, -1]], dtype=jnp.int8))
    to_pri = _zero_action(1, 2)._replace(switch_slot=jnp.asarray([[0, -1]], dtype=jnp.int8))

    # Primary -> Knife: 1.10s draw timer, primary clip preserved.
    o1 = step_ballistics(key, ag0, state.perception, to_knife, tables, config)
    assert int(o1.agents.weapon.slot[0, 0]) == WEAPON_SLOT_KNIFE
    assert np.isclose(float(o1.agents.weapon.draw_timer[0, 0]), KNIFE_DRAW_TIME, atol=1e-5)

    # Cannot start knife swing while draw_timer > 0.
    fire_0 = _zero_action(1, 2)._replace(fire=jnp.asarray([[True, False]], dtype=jnp.bool_))
    o_draw = step_ballistics(key, o1.agents, state.perception, fire_0, tables, config)
    assert float(o_draw.agents.weapon.swing_timer[0, 0]) == 0.0

    # Once knife draw finishes, Knife -> Secondary: 1.10s draw timer, secondary clip (15) restored!
    ready1 = o1.agents._replace(
        weapon=o1.agents.weapon._replace(draw_timer=jnp.zeros_like(o1.agents.weapon.draw_timer))
    )
    o2 = step_ballistics(key, ready1, state.perception, to_sec, tables, config)
    assert int(o2.agents.weapon.slot[0, 0]) == 1
    assert int(o2.agents.weapon.ammo_in_clip[0, 0]) == 15
    assert int(o2.agents.weapon.other_slot_clip[0, 0]) == 30
    assert np.isclose(float(o2.agents.weapon.draw_timer[0, 0]), KNIFE_DRAW_TIME, atol=1e-5)

    # Secondary -> Knife -> Primary (after each draw completes): primary clip (30) and secondary clip (15) preserved!
    ready2 = o2.agents._replace(
        weapon=o2.agents.weapon._replace(draw_timer=jnp.zeros_like(o2.agents.weapon.draw_timer))
    )
    o3 = step_ballistics(key, ready2, state.perception, to_knife, tables, config)
    assert int(o3.agents.weapon.slot[0, 0]) == WEAPON_SLOT_KNIFE
    ready3 = o3.agents._replace(
        weapon=o3.agents.weapon._replace(draw_timer=jnp.zeros_like(o3.agents.weapon.draw_timer))
    )
    o4 = step_ballistics(key, ready3, state.perception, to_pri, tables, config)
    assert int(o4.agents.weapon.slot[0, 0]) == 0
    assert int(o4.agents.weapon.ammo_in_clip[0, 0]) == 30
    assert int(o4.agents.weapon.other_slot_clip[0, 0]) == 15
    assert np.isclose(float(o4.agents.weapon.draw_timer[0, 0]), KNIFE_DRAW_TIME, atol=1e-5)


def test_real_weapon_reload_timings_from_weapon_timings_table() -> None:
    """Real theater weapons load per-weapon reload timings, drum variants, low-ammo belts, and synthetic fallbacks."""
    ws_doc = default_game_weapon_stats_doc()
    wt_doc = default_game_weapon_timings_doc()
    bt = _build_ballistics_from_weapon_stats(ws_doc, weapon_timings_doc=wt_doc)

    weapons = ws_doc["weapons"]
    ammo = ws_doc["ammo"]
    firearm_names = [
        name
        for name in sorted(weapons)
        if extract_weapon_row(weapons[name], ammo, weapon_name=name, cocking_map=wt_doc["cocking"]) is not None
    ]
    idx = {name: i for i, name in enumerate(firearm_names)}

    m249_i = idx["weapon_m249"]
    rpk_i = idx["weapon_rpk"]
    m4_i = idx["weapon_m4a1"]
    assert np.isclose(float(bt.reload_time_tactical[m249_i]), 7.1875, atol=1e-4)
    assert np.isclose(float(bt.reload_time_dry[m249_i]), 9.2812, atol=1e-4)
    assert bt.reload_low_ammo_count is not None
    assert bt.reload_time_low_ammo is not None
    assert int(bt.reload_low_ammo_count[m249_i]) == 15
    assert np.isclose(float(bt.reload_time_low_ammo[m249_i]), 7.9687, atol=1e-4)
    assert np.isclose(float(bt.reload_time_tactical[rpk_i]), 3.5468, atol=1e-4)
    assert np.isclose(float(bt.reload_time_dry[rpk_i]), 5.3125, atol=1e-4)
    assert np.isclose(float(bt.reload_time_tactical[m4_i]), 2.8437, atol=1e-4)
    assert float(bt.reload_time_tactical[m249_i]) > float(bt.reload_time_tactical[rpk_i]) > 2.2

    # Drum magazine (_MAG1) suffix on Galil SAR yields its longer reload timing.
    galil_std = extract_weapon_row(
        weapons["weapon_galil_sar"],
        ammo,
        weapon_name="weapon_galil_sar",
        reloads_map=wt_doc["reloads"],
    )
    galil_drum = extract_weapon_row(
        weapons["weapon_galil_sar"],
        ammo,
        weapon_name="weapon_galil_sar",
        reloads_map=wt_doc["reloads"],
        suffixes=("_MAG1",),
    )
    assert galil_std is not None
    assert galil_drum is not None
    assert np.isclose(galil_std["reload_tactical"], 2.1875, atol=1e-4)
    assert np.isclose(galil_drum["reload_tactical"], 3.6562, atol=1e-4)
    assert np.isclose(galil_drum["reload_gap_dry"], 3.9218, atol=1e-4)

    # Unknown synthetic weapon falls back to default 2.2 / 2.8 scaled by reload_speed with 0.0 gap.
    synth_row = extract_weapon_row(
        {"ammo": next(iter(ammo)), "values": {"rounds_per_minute": 600.0, "reload_speed": 2.0}},
        ammo,
        weapon_name="weapon_synthetic_unknown",
        reloads_map=wt_doc["reloads"],
    )
    assert synth_row is not None
    assert np.isclose(synth_row["reload_tactical"], 1.1, atol=1e-5)
    assert np.isclose(synth_row["reload_dry"], 1.4, atol=1e-5)
    assert synth_row["reload_gap_tactical"] == 0.0

    # Runtime check: M249 at <= 15 rounds enters RELOAD_LOW_AMMO (7.9687s) vs RELOAD_TACTICAL (7.1875s) above 15.
    state, config = _setup_duel()
    tables = _make_tables(bt, config.caps)
    key = jax.random.PRNGKey(401)
    reload_0 = _zero_action(1, 4)._replace(reload=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))

    w_low = state.agents.weapon._replace(
        weapon_id=state.agents.weapon.weapon_id.at[:, 0].set(m249_i),
        ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(10),
        ammo_reserve=state.agents.weapon.ammo_reserve.at[:, 0].set(200),
    )
    out_low = step_ballistics(key, state.agents._replace(weapon=w_low), state.perception, reload_0, tables, config)
    assert int(out_low.agents.weapon.reload_kind[0, 0]) == RELOAD_LOW_AMMO
    assert np.isclose(float(out_low.agents.weapon.reload_timer[0, 0]), 7.9687, atol=1e-4)

    w_mid = w_low._replace(ammo_in_clip=w_low.ammo_in_clip.at[:, 0].set(50))
    out_mid = step_ballistics(key, state.agents._replace(weapon=w_mid), state.perception, reload_0, tables, config)
    assert int(out_mid.agents.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL
    assert np.isclose(float(out_mid.agents.weapon.reload_timer[0, 0]), 7.1875, atol=1e-4)


def test_round_by_round_reload_progression_and_fire_aim_interrupt() -> None:
    """Single-round weapons load one shell at a time and cleanly interrupt on fire or aim."""
    state, config = _setup_duel()
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([6], dtype=jnp.int16),
        single_round=jnp.asarray([True], dtype=jnp.bool_),
        reload_first_round=jnp.asarray([0.3], dtype=jnp.float32),
        reload_per_round=jnp.asarray([0.2], dtype=jnp.float32),
        reload_finish=jnp.asarray([0.1], dtype=jnp.float32),
        reload_interrupt=jnp.asarray([0.2], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    key = jax.random.PRNGKey(402)
    idle = _zero_action(1, 4)
    reload_0 = idle._replace(reload=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    fire_0 = idle._replace(fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    aim_0 = idle._replace(sights_up=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))

    w0 = state.agents.weapon._replace(
        ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(2),
        ammo_reserve=state.agents.weapon.ammo_reserve.at[:, 0].set(10),
    )
    ag = state.agents._replace(weapon=w0)

    # Start reload: enters RELOAD_ROUND_INSERT with first_round=0.3s.
    o = step_ballistics(key, ag, state.perception, reload_0, tables, config)
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_ROUND_INSERT
    assert int(o.agents.weapon.ammo_in_clip[0, 0]) == 2

    # Tick 3 times (0.3s): 1st shell goes in (2 -> 3, reserve 10 -> 9), continues loading.
    for _ in range(3):
        o = step_ballistics(key, o.agents, state.perception, idle, tables, config)
    assert int(o.agents.weapon.ammo_in_clip[0, 0]) == 3
    assert int(o.agents.weapon.ammo_reserve[0, 0]) == 9
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_ROUND_INSERT

    # Press fire while shell 2 is being inserted -> load_stop latches True.
    o = step_ballistics(key, o.agents, state.perception, fire_0, tables, config)
    assert bool(o.agents.weapon.load_stop[0, 0]) is True
    assert bool(o.fired[0, 0]) is False

    # Next tick completes shell 2 (3 -> 4), transitions to RELOAD_ROUND_FINISH instead of loading shell 3.
    o = step_ballistics(key, o.agents, state.perception, idle, tables, config)
    assert int(o.agents.weapon.ammo_in_clip[0, 0]) == 4
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_ROUND_FINISH
    assert bool(o.agents.weapon.load_stop[0, 0]) is False
    assert float(o.agents.weapon.fire_cooldown[0, 0]) > 0.15

    # After finish (0.1s) reload ends; after interrupt (0.2s total) agent can immediately fire shell 4.
    o = step_ballistics(key, o.agents, state.perception, idle, tables, config)
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    o_fire = step_ballistics(key, o.agents, state.perception, fire_0, tables, config)
    assert bool(o_fire.fired[0, 0]) is True
    assert int(o_fire.agents.weapon.ammo_in_clip[0, 0]) == 3

    # Aim press (sights_up) during round-by-round reload also interrupts cleanly after current shell.
    o_aim = step_ballistics(key, ag, state.perception, reload_0, tables, config)
    o_aim = step_ballistics(key, o_aim.agents, state.perception, aim_0, tables, config)
    assert bool(o_aim.agents.weapon.load_stop[0, 0]) is True
    for _ in range(2):
        o_aim = step_ballistics(key, o_aim.agents, state.perception, idle, tables, config)
    assert int(o_aim.agents.weapon.ammo_in_clip[0, 0]) == 3
    assert int(o_aim.agents.weapon.reload_kind[0, 0]) == RELOAD_ROUND_FINISH


def test_speedloader_and_stripper_clip_batch_reloads() -> None:
    """Speedloaders batch all missing rounds; stripper clips batch whole clips and fall back to singles."""
    ws_doc = default_game_weapon_stats_doc()
    wt_doc = default_game_weapon_timings_doc()
    cobra_row = extract_weapon_row(
        ws_doc["weapons"]["weapon_cobra"],
        ws_doc["ammo"],
        weapon_name="weapon_cobra",
        reloads_map=wt_doc["reloads"],
        by_round_map=wt_doc["by_round"],
        abilities=("speedreload",),
    )
    assert cobra_row is not None
    assert cobra_row["reload_clip_load"] == 6
    assert cobra_row["reload_clip_whole"] is False
    assert np.isclose(cobra_row["reload_tactical"], 1.9531, atol=1e-4)
    assert np.isclose(cobra_row["reload_gap_tactical"], 2.3281, atol=1e-4)

    # Stripper-clip gun: 10-round mag, 5-round clips, 2nd clip on dry reload.
    state, config = _setup_duel()
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([10], dtype=jnp.int16),
        single_round=jnp.asarray([True], dtype=jnp.bool_),
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.2], dtype=jnp.float32),
        reload_first_round=jnp.asarray([0.2], dtype=jnp.float32),
        reload_per_round=jnp.asarray([0.1], dtype=jnp.float32),
        reload_finish=jnp.asarray([0.1], dtype=jnp.float32),
        reload_clip_load=jnp.asarray([5], dtype=jnp.int16),
        reload_clip_whole=jnp.asarray([True], dtype=jnp.bool_),
        reload_clip_next=jnp.asarray([0.2], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    key = jax.random.PRNGKey(403)
    idle = _zero_action(1, 4)
    reload_0 = idle._replace(reload=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))

    # Dry reload from 0 with 15 reserve -> 1st clip (0->5), RELOAD_SECOND_CLIP, 2nd clip (5->10).
    w_dry = state.agents.weapon._replace(
        ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(0),
        ammo_reserve=state.agents.weapon.ammo_reserve.at[:, 0].set(15),
    )
    o = step_ballistics(key, state.agents._replace(weapon=w_dry), state.perception, reload_0, tables, config)
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_DRY
    for _ in range(2):
        o = step_ballistics(key, o.agents, state.perception, idle, tables, config)
    assert int(o.agents.weapon.ammo_in_clip[0, 0]) == 5
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_SECOND_CLIP
    for _ in range(2):
        o = step_ballistics(key, o.agents, state.perception, idle, tables, config)
    assert int(o.agents.weapon.ammo_in_clip[0, 0]) == 10
    assert int(o.agents.weapon.ammo_reserve[0, 0]) == 5
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE

    # Partial reload with only 3 missing (7/10) cannot fit a 5-round stripper clip -> round-by-round.
    w_part = w_dry._replace(ammo_in_clip=w_dry.ammo_in_clip.at[:, 0].set(7))
    o_part = step_ballistics(key, state.agents._replace(weapon=w_part), state.perception, reload_0, tables, config)
    assert int(o_part.agents.weapon.reload_kind[0, 0]) == RELOAD_ROUND_INSERT


def test_reload_without_spares_blocks_fire_for_half_second() -> None:
    """Pressing reload with a partial clip and no spare ammo blocks firing for 0.5 seconds."""
    state, config = _setup_duel()
    tables = _make_tables(default_ballistics_tables(), config.caps)
    key = jax.random.PRNGKey(404)
    idle = _zero_action(1, 4)
    reload_0 = idle._replace(reload=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    fire_0 = idle._replace(fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    reload_and_fire = reload_0._replace(fire=fire_0.fire)

    # Partial clip (10/30) with zero reserve and zero spare mags -> 0.5s fire_cooldown block.
    w_no_spare = state.agents.weapon._replace(
        ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(10),
        ammo_reserve=state.agents.weapon.ammo_reserve.at[:, 0].set(0),
        spare_mags=jnp.zeros_like(state.agents.weapon.spare_mags),
    )
    o = step_ballistics(
        key, state.agents._replace(weapon=w_no_spare), state.perception, reload_and_fire, tables, config
    )
    assert int(o.agents.weapon.reload_kind[0, 0]) == RELOAD_NONE
    assert bool(o.fired[0, 0]) is False
    assert np.isclose(float(o.agents.weapon.fire_cooldown[0, 0]), NO_SPARE_RELOAD_BLOCK_SECONDS, atol=1e-5)

    # Still blocked for 4 ticks (0.4s), then fires on tick 5 (0.5s elapsed).
    for _ in range(4):
        o = step_ballistics(key, o.agents, state.perception, fire_0, tables, config)
        assert bool(o.fired[0, 0]) is False
    o = step_ballistics(key, o.agents, state.perception, fire_0, tables, config)
    assert bool(o.fired[0, 0]) is True
    assert int(o.agents.weapon.ammo_in_clip[0, 0]) == 9

    # Full clip (30/30) with no spares does NOT trigger the 0.5s fire block.
    w_full = w_no_spare._replace(ammo_in_clip=w_no_spare.ammo_in_clip.at[:, 0].set(30))
    o_full = step_ballistics(key, state.agents._replace(weapon=w_full), state.perception, reload_0, tables, config)
    assert float(o_full.agents.weapon.fire_cooldown[0, 0]) == 0.0


def test_holstered_uncocked_bolt_gun_forces_cocking_after_next_draw() -> None:
    """Holstering a bolt/pump gun before cocking finishes adds cocking_time to its next draw."""
    state, config = _setup_duel()
    # Weapon 0: bolt rifle (cocking=1.5s, interval=1.6s, draw=0.4s); Weapon 1: pistol (cocking=0.0s, draw=0.3s).
    base = default_ballistics_tables()
    wt = BallisticsTables(
        clip_size=jnp.asarray([5, 15], dtype=jnp.int16),
        fire_interval=jnp.asarray([1.6, 0.15], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([2.0, 1.5], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.5, 1.8], dtype=jnp.float32),
        draw_time=jnp.asarray([0.4, 0.3], dtype=jnp.float32),
        sights_time=jnp.asarray([0.25, 0.2], dtype=jnp.float32),
        base_damage=jnp.asarray([100.0, 35.0], dtype=jnp.float32),
        min_damage=jnp.asarray([80.0, 20.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([500.0, 300.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2500.0, 1500.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7], [1.0, 4.0, 0.7]], dtype=jnp.float32),
        penetration_power=jnp.asarray([200.0, 80.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([2.0, 1.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.5, 0.4], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0, 6.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.02, 0.03], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.001, 0.004], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.01, 0.01], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.08, 0.08], dtype=jnp.float32),
        suppression_increment=jnp.asarray([40.0, 20.0], dtype=jnp.float32),
        armour_loss=base.armour_loss,
        armour_hitgroup_mult=base.armour_hitgroup_mult,
        armour_pen_damage_scale=base.armour_pen_damage_scale,
        friendly_fire_scale=base.friendly_fire_scale,
        cocking_time=jnp.asarray([1.5, 0.0], dtype=jnp.float32),
    )
    tables = _make_tables(wt, config.caps)
    key = jax.random.PRNGKey(405)
    idle = _zero_action(1, 4)
    fire_0 = idle._replace(fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    to_sec = idle._replace(switch_slot=jnp.asarray([[1, -1, -1, -1]], dtype=jnp.int8))
    to_pri = idle._replace(switch_slot=jnp.asarray([[0, -1, -1, -1]], dtype=jnp.int8))
    to_knife = idle._replace(switch_slot=jnp.asarray([[WEAPON_SLOT_KNIFE, -1, -1, -1]], dtype=jnp.int8))

    w0 = state.agents.weapon._replace(
        slot=state.agents.weapon.slot.at[:, 0].set(0),
        weapon_id=state.agents.weapon.weapon_id.at[:, 0].set(0),
        ammo_in_clip=state.agents.weapon.ammo_in_clip.at[:, 0].set(5),
        other_slot_weapon_id=state.agents.weapon.other_slot_weapon_id.at[:, 0].set(1),
        other_slot_clip=state.agents.weapon.other_slot_clip.at[:, 0].set(15),
        racked=jnp.ones((1, 4), dtype=jnp.bool_),
        other_slot_racked=jnp.ones((1, 4), dtype=jnp.bool_),
    )
    ag0 = state.agents._replace(weapon=w0)

    # 1. Fire bolt rifle -> uncocked=True; switch to pistol before cocking finishes -> other_slot_uncocked=True.
    o1 = step_ballistics(key, ag0, state.perception, fire_0, tables, config)
    assert bool(o1.fired[0, 0]) is True
    assert bool(o1.agents.weapon.uncocked[0, 0]) is True

    o2 = step_ballistics(key, o1.agents, state.perception, to_sec, tables, config)
    assert int(o2.agents.weapon.slot[0, 0]) == 1
    assert bool(o2.agents.weapon.uncocked[0, 0]) is False
    assert bool(o2.agents.weapon.other_slot_uncocked[0, 0]) is True

    # 2. After pistol draw finishes, switch back to bolt rifle -> draw_timer is draw (0.4s) + cocking (1.5s) = 1.9s.
    o2_ready = o2.agents._replace(
        weapon=o2.agents.weapon._replace(draw_timer=jnp.zeros_like(o2.agents.weapon.draw_timer))
    )
    o3 = step_ballistics(key, o2_ready, state.perception, to_pri, tables, config)
    assert int(o3.agents.weapon.slot[0, 0]) == 0
    assert np.isclose(float(o3.agents.weapon.draw_timer[0, 0]), 1.9, atol=1e-5)
    assert bool(o3.agents.weapon.uncocked[0, 0]) is True

    # Advance 19 ticks (1.9s) until draw + cocking completes -> uncocked clears and agent can fire again.
    cur = o3.agents
    for _ in range(19):
        cur = step_ballistics(key, cur, state.perception, idle, tables, config).agents
    assert float(cur.weapon.draw_timer[0, 0]) == 0.0
    assert bool(cur.weapon.uncocked[0, 0]) is False

    # 3. Switching to knife while uncocked and returning to primary (after knife draw finishes) also adds cocking_time.
    o_k1 = step_ballistics(key, cur, state.perception, fire_0, tables, config)
    assert bool(o_k1.agents.weapon.uncocked[0, 0]) is True
    o_k2 = step_ballistics(key, o_k1.agents, state.perception, to_knife, tables, config)
    assert bool(o_k2.agents.weapon.uncocked[0, 0]) is True
    o_k2_ready = o_k2.agents._replace(
        weapon=o_k2.agents.weapon._replace(draw_timer=jnp.zeros_like(o_k2.agents.weapon.draw_timer))
    )
    o_k3 = step_ballistics(key, o_k2_ready, state.perception, to_pri, tables, config)
    assert np.isclose(float(o_k3.agents.weapon.draw_timer[0, 0]), KNIFE_DRAW_TIME + 1.5, atol=1e-5)

    # 4. Letting cocking complete before switching does NOT add cocking_time on next draw.
    cur_done = ag0
    cur_done = step_ballistics(key, cur_done, state.perception, fire_0, tables, config).agents
    for _ in range(16):
        cur_done = step_ballistics(key, cur_done, state.perception, idle, tables, config).agents
    assert bool(cur_done.weapon.uncocked[0, 0]) is False
    o_sw1 = step_ballistics(key, cur_done, state.perception, to_sec, tables, config)
    assert bool(o_sw1.agents.weapon.other_slot_uncocked[0, 0]) is False
    o_sw1_ready = o_sw1.agents._replace(
        weapon=o_sw1.agents.weapon._replace(draw_timer=jnp.zeros_like(o_sw1.agents.weapon.draw_timer))
    )
    o_sw2 = step_ballistics(key, o_sw1_ready, state.perception, to_pri, tables, config)
    assert np.isclose(float(o_sw2.agents.weapon.draw_timer[0, 0]), 0.4, atol=1e-5)

    # 5. Firing the last round (clip 1 -> 0) does NOT set uncocked.
    ag_last = ag0._replace(weapon=w0._replace(ammo_in_clip=w0.ammo_in_clip.at[:, 0].set(1)))
    o_last = step_ballistics(key, ag_last, state.perception, fire_0, tables, config)
    assert int(o_last.agents.weapon.ammo_in_clip[0, 0]) == 0
    assert bool(o_last.agents.weapon.uncocked[0, 0]) is False


def test_bullet_hit_reduces_target_stamina_by_quarter_damage() -> None:
    """Taking bullet damage deducts 0.25 * damage from target stamina (clamped at 0) when enabled."""
    from mapgen.sim.stamina import DAMAGE_TAKE_FRAC  # noqa: PLC0415

    state, config = _setup_duel(batch_size=1, num_agents=4, target_pos_x=150.0)
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([40.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _make_tables(weapon_tables=wt, caps=config.caps)
    agents = state.agents._replace(stamina=jnp.full((1, 4), 100.0, dtype=jnp.float32))
    action = _zero_action(1, 4)._replace(fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))

    out = step_ballistics(jax.random.PRNGKey(7), agents, state.perception, action, tables, config)
    dmg = float(out.damage_taken[0, 1])
    assert dmg > 0.0
    assert np.isclose(float(out.agents.stamina[0, 1]), 100.0 - DAMAGE_TAKE_FRAC * dmg, atol=1e-4)

    # Low starting stamina clamps cleanly at 0.0.
    low_agents = agents._replace(stamina=jnp.full((1, 4), 2.0, dtype=jnp.float32))
    out_low = step_ballistics(jax.random.PRNGKey(7), low_agents, state.perception, action, tables, config)
    assert float(out_low.agents.stamina[0, 1]) == 0.0

    # Disabled stamina leaves target stamina unchanged.
    cfg_no_stam = SimConfig(dt=0.1, caps=config.caps, enable_stamina=False)
    out_no_stam = step_ballistics(jax.random.PRNGKey(7), agents, state.perception, action, tables, cfg_no_stam)
    assert float(out_no_stam.agents.stamina[0, 1]) == 100.0


def test_lean_rotates_recoil_kick_sideways() -> None:
    """Leaning rolls the vertical recoil kick sideways by up to 10 degrees at full lean."""
    state, config = _setup_duel(batch_size=1, num_agents=4, target_pos_x=200.0)
    wt = default_ballistics_tables()._replace(
        recoil_pitch_per_shot=jnp.asarray([2.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_aim_punch=jnp.asarray([0.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _make_tables(weapon_tables=wt, caps=config.caps)
    action = _zero_action(1, 4)._replace(fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))

    def fire_with_lean(lean_val: float) -> tuple[float, float]:
        ag = state.agents._replace(
            motor=state.agents.motor._replace(lean=jnp.full((1, 4), lean_val, dtype=jnp.float32)),
        )
        out = step_ballistics(jax.random.PRNGKey(11), ag, state.perception, action, tables, config)
        return float(out.agents.pitch[0, 0]), float(out.agents.yaw[0, 0])

    pitch_0, yaw_0 = fire_with_lean(0.0)
    pitch_r, yaw_r = fire_with_lean(1.0)
    pitch_l, yaw_l = fire_with_lean(-1.0)

    assert yaw_0 == 0.0
    assert pitch_0 > 0.0
    assert yaw_r < 0.0
    assert yaw_l > 0.0
    assert np.isclose(yaw_l, -yaw_r, atol=1e-5)
    assert np.isclose(pitch_r, pitch_l, atol=1e-5)
    assert np.isclose(abs(yaw_r) / pitch_r, math.tan(math.radians(10.0)), rtol=1e-4)
