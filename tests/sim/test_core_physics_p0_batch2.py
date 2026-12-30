"""Unit tests for core physics parity fixes across explosives, lean, separation, and objectives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.ballistics import (
    CombatAction,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.explosives import (
    DEFAULT_GRAVITY,
    ORD_FLASH,
    ORD_FRAG,
    ORD_NONE,
    OrdnanceAction,
    default_explosives_tables,
    step_explosives,
)
from mapgen.sim.core.movement import STAND_EYE_HEIGHT, idle_move_action, step_movement
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.hullfield import HULL_HALF_WIDTH


def _make_tables(
    caps: BucketCaps,
    *,
    hull_grid: jax.Array | None = None,
    hull_sdf_stand: jax.Array | None = None,
    sight_bvh: SightBVH | None = None,
    objective_zones: jax.Array | None = None,
    spawn_zones: jax.Array | None = None,
    area_centers: jax.Array | None = None,
    num_areas: int = 4,
) -> SimStaticTables:
    if area_centers is None:
        centers = np.zeros((caps.areas, 3), dtype=np.float32)
        for i in range(num_areas):
            centers[i] = [i * 200.0, 0.0, 0.0]
        area_centers_arr = jnp.asarray(centers, dtype=jnp.float32)
    else:
        area_centers_arr = area_centers
    return SimStaticTables(
        area_centers=area_centers_arr,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.zeros((caps.areas, caps.areas), dtype=jnp.int32),
        walk_dist=jnp.zeros((caps.areas, caps.areas), dtype=jnp.float32),
        num_areas=jnp.int32(num_areas),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        hull_grid=hull_grid,
        hull_sdf_stand=hull_sdf_stand,
        sight_bvh=sight_bvh,
        weapon_tables=default_ballistics_tables(),
        explosive_tables=default_explosives_tables(),
        objective_zones=objective_zones,
        spawn_zones=spawn_zones,
    )


def _wall_bvh_x(x_plane: float, y_min: float, y_max: float, z_min: float, z_max: float) -> SightBVH:
    verts = np.asarray(
        [
            [x_plane, y_min, z_min],
            [x_plane, y_max, z_min],
            [x_plane, y_max, z_max],
            [x_plane, y_min, z_max],
        ],
        dtype=np.float64,
    )
    tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return build_sight_bvh(verts, tris)


def _zero_ord_action(batch_size: int, num_agents: int) -> OrdnanceAction:
    return OrdnanceAction(
        throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
        throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )


def test_grenade_bounces_off_interior_hull_grid_wall() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    alive = jnp.asarray([[True, False, False, False]], dtype=jnp.bool_)
    agents = state.agents._replace(
        pos=jnp.asarray([[[64.0, 128.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
        alive=alive,
        active_mask=alive,
        team=jnp.full((1, 4), TEAM_SECURITY, dtype=jnp.int8),
    )

    # Interior solid wall at grid column x=8 (world x in [128, 144)).
    hull_grid = jnp.zeros((20, 20), dtype=jnp.float32).at[8, :].set(jnp.nan)
    tables = _make_tables(caps, hull_grid=hull_grid)

    throw_act = _zero_ord_action(1, 4)._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([400.0, 0.0, 0.0])),
    )
    key = jax.random.PRNGKey(1)
    out = step_explosives(key, agents, state.perception, state.world, throw_act, tables, config)
    idle = _zero_ord_action(1, 4)
    for _ in range(3):
        out = step_explosives(key, out.agents, out.perception, out.world, idle, tables, config)

    # Grenade must stay on the near side of the wall and reverse its X velocity.
    assert float(out.world.ordnance_pos[0, 0, 0]) < 128.0
    assert float(out.world.ordnance_vel[0, 0, 0]) < 0.0


def test_grenade_bounces_off_interior_hull_sdf_wall() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(2), 1, caps)
    alive = jnp.asarray([[True, False, False, False]], dtype=jnp.bool_)
    agents = state.agents._replace(
        pos=jnp.asarray([[[64.0, 128.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
        alive=alive,
        active_mask=alive,
        team=jnp.full((1, 4), TEAM_SECURITY, dtype=jnp.int8),
    )

    sdf = jnp.full((20, 20), 16.0, dtype=jnp.float32).at[8, :].set(-8.0)
    tables = _make_tables(caps, hull_sdf_stand=sdf)

    throw_act = _zero_ord_action(1, 4)._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([400.0, 0.0, 0.0])),
    )
    key = jax.random.PRNGKey(3)
    out = step_explosives(key, agents, state.perception, state.world, throw_act, tables, config)
    idle = _zero_ord_action(1, 4)
    for _ in range(3):
        out = step_explosives(key, out.agents, out.perception, out.world, idle, tables, config)

    assert float(out.world.ordnance_pos[0, 0, 0]) < 128.0
    assert float(out.world.ordnance_vel[0, 0, 0]) < 0.0


def test_detonation_origin_bvh_blocks_blast_flash_deafness_and_suppression() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, max_bounce_substeps=1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(4), 1, caps)
    alive = jnp.asarray([[True, True, True, False]], dtype=jnp.bool_)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    # Wall sits at x=150. Agent 0 (owner) and agent 2 (shielded victim) are at x<150;
    # agent 1 (exposed victim) and detonation origin are at x>150.
    pos = jnp.asarray(
        [[[50.0, 0.0, 0.0], [200.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 180.0, 0.0, 0.0]], dtype=jnp.float32)
    agents = state.agents._replace(pos=pos, yaw=yaw, alive=alive, active_mask=alive, team=team)
    # Sight matrix is all False so owner cannot see agent 1; detonation-origin LOS must still hit agent 1.
    perc = state.perception._replace(sight_matrix=jnp.zeros((1, 4, 4), dtype=jnp.bool_))
    bvh = _wall_bvh_x(150.0, -200.0, 200.0, 0.0, 200.0)
    tables = _make_tables(caps, sight_bvh=bvh)

    # Frag detonation at x=180 (same side of wall as agent 1, opposite side from agent 2).
    frag_world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([180.0, 0.0, 10.0])),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(jnp.int16(1)),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(jnp.int16(0)),
    )
    key = jax.random.PRNGKey(5)
    frag_out = step_explosives(key, agents, perc, frag_world, _zero_ord_action(1, 4), tables, config)
    assert float(frag_out.blast_damage[0, 1]) > 100.0
    assert int(frag_out.perception.deaf_ticks[0, 1]) > 0
    assert float(frag_out.perception.suppression[0, 1]) > 0.0
    # Agent 2 is within blast radius (80u < 350u) but behind the x=150 wall.
    assert float(frag_out.blast_damage[0, 2]) == 0.0
    assert int(frag_out.perception.deaf_ticks[0, 2]) == 0
    assert float(frag_out.perception.suppression[0, 2]) == 0.0

    # Flashbang detonation at x=180: agent 1 is blinded/deafened/suppressed, agent 2 behind wall is unaffected.
    flash_world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([180.0, 0.0, 10.0])),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FLASH),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(jnp.int16(1)),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(jnp.int16(0)),
    )
    flash_out = step_explosives(key, agents, perc, flash_world, _zero_ord_action(1, 4), tables, config)
    assert int(flash_out.perception.blind_ticks[0, 1]) > 0
    assert int(flash_out.perception.deaf_ticks[0, 1]) > 0
    assert float(flash_out.perception.suppression[0, 1]) > 0.0
    assert int(flash_out.perception.blind_ticks[0, 2]) == 0
    assert int(flash_out.perception.deaf_ticks[0, 2]) == 0
    assert float(flash_out.perception.suppression[0, 2]) == 0.0


def test_lean_offsets_shift_peek_sightline_around_wall() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, enable_rays=False, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(6), 1, caps)
    alive = jnp.asarray([[True, True, False, False]], dtype=jnp.bool_)
    # Wall at x=100 covers y <= 0. Viewer at (80, -8, 0) looking +X (yaw=0), target at (150, 10, 0).
    pos = jnp.asarray(
        [[[80.0, -8.0, 0.0], [150.0, 10.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 180.0, 0.0, 0.0]], dtype=jnp.float32)
    agents_center = state.agents._replace(
        pos=pos,
        yaw=yaw,
        alive=alive,
        active_mask=alive,
        area_idx=jnp.zeros((1, 4), dtype=jnp.int32),
    )
    bvh = _wall_bvh_x(100.0, -200.0, 0.0, 0.0, 200.0)
    tables = _make_tables(caps, sight_bvh=bvh)

    perc_center = step_perception(jax.random.PRNGKey(7), agents_center, state.perception, state.world, tables, config)
    assert bool(perc_center.sight_matrix[0, 0, 1]) is False

    # Lean left (shot_y=+14, shot_z=-11) shifts viewer eye from y=-8 to y=+6, clearing the wall edge at y=0.
    lean_offsets = state.agents.motor.lean_offsets.at[0, 0].set(jnp.asarray([14.0, -11.0, 16.73], dtype=jnp.float32))
    agents_lean = agents_center._replace(
        motor=agents_center.motor._replace(lean=jnp.asarray([[-1.0, 0.0, 0.0, 0.0]]), lean_offsets=lean_offsets)
    )
    perc_lean = step_perception(jax.random.PRNGKey(7), agents_lean, state.perception, state.world, tables, config)
    assert bool(perc_lean.sight_matrix[0, 0, 1]) is True


def test_lean_offsets_shift_bullet_origin_and_head_hitbox() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(8), 1, caps)
    wt = default_ballistics_tables()._replace(
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _make_tables(caps)._replace(weapon_tables=wt)
    alive = jnp.asarray([[True, True, False, False]], dtype=jnp.bool_)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    weapon = state.agents.weapon._replace(
        weapon_id=jnp.zeros((1, 4), dtype=jnp.int32),
        ammo_in_clip=jnp.full((1, 4), 30, dtype=jnp.int16),
        spread=jnp.zeros((1, 4), dtype=jnp.float32),
    )
    perc = state.perception._replace(sight_matrix=jnp.ones((1, 4, 4), dtype=jnp.bool_))
    fire_act = CombatAction(
        fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        reload=jnp.zeros((1, 4), dtype=jnp.bool_),
        switch_slot=jnp.full((1, 4), NO_INDEX, dtype=jnp.int8),
        sights_up=jnp.zeros((1, 4), dtype=jnp.bool_),
        aim_group=jnp.zeros((1, 4), dtype=jnp.int8),
    )

    # 1. Muzzle origin shifts with shooter lean: shooter at (0, 0, 0) facing +X, target at (200, 20, 0).
    # Without lean, ray at y=0 misses standing chest cylinder (r=9.1) centered at y=20.
    pos_muzzle = jnp.asarray(
        [[[0.0, 0.0, 0.0], [200.0, 20.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    agents_unleaned = state.agents._replace(
        pos=pos_muzzle,
        yaw=jnp.asarray([[0.0, 180.0, 0.0, 0.0]], dtype=jnp.float32),
        alive=alive,
        active_mask=alive,
        team=team,
        weapon=weapon,
    )
    out_miss = step_ballistics(jax.random.PRNGKey(9), agents_unleaned, perc, fire_act, tables, config)
    assert float(out_miss.damage_taken[0, 1]) == 0.0

    # With left lean (shot_y=+14, shot_z=-11), bullet starts at y=+14, z=53 and hits chest (r=9.1) at y=20.
    lean_shooter = agents_unleaned.motor.lean_offsets.at[0, 0].set(jnp.asarray([14.0, -11.0, 16.73], dtype=jnp.float32))
    agents_leaned = agents_unleaned._replace(motor=agents_unleaned.motor._replace(lean_offsets=lean_shooter))
    out_hit = step_ballistics(jax.random.PRNGKey(9), agents_leaned, perc, fire_act, tables, config)
    assert float(out_hit.damage_taken[0, 1]) > 0.0

    # 2. Target head hitbox shifts with target lean: target at (200, 0, 0) facing -X (yaw=180) leans right
    # (head_y=-29.66, shot_z=-11.0). For yaw=180, left=(0, -1), so head moves to world y = +29.66, z in [54, 64].
    target_lean = state.agents.motor.lean_offsets.at[0, 1].set(jnp.asarray([-27.0, -11.0, -29.66], dtype=jnp.float32))
    # Shooter at (0, 29.66, -5.0) aiming straight +X at z=59 hits the leaned head (headshot = 4x -> lethal 100).
    pos_head_hit = jnp.asarray(
        [[[0.0, 29.66, -5.0], [200.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    agents_head_hit = agents_unleaned._replace(
        pos=pos_head_hit,
        motor=agents_unleaned.motor._replace(lean_offsets=target_lean),
    )
    out_head = step_ballistics(jax.random.PRNGKey(10), agents_head_hit, perc, fire_act, tables, config)
    assert float(out_head.damage_taken[0, 1]) >= 100.0
    assert bool(out_head.agents.alive[0, 1]) is False

    # Aiming at the unleaned head position (y=0, z=70) misses the leaned-away head completely.
    pos_head_miss = jnp.asarray(
        [[[0.0, 0.0, 6.0], [200.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    agents_head_miss = agents_unleaned._replace(
        pos=pos_head_miss,
        motor=agents_unleaned.motor._replace(lean_offsets=target_lean),
    )
    out_head_miss = step_ballistics(jax.random.PRNGKey(10), agents_head_miss, perc, fire_act, tables, config)
    assert float(out_head_miss.damage_taken[0, 1]) == 0.0


def test_teammates_do_not_hard_separate_while_enemies_do() -> None:
    caps = BucketCaps(agents=2, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(11), 2, caps)
    tables = _make_tables(caps)
    pos = jnp.asarray(
        [
            [[100.0, 100.0, 0.0], [102.0, 100.0, 0.0]],  # Lane 0: teammates
            [[100.0, 100.0, 0.0], [102.0, 100.0, 0.0]],  # Lane 1: enemies
        ],
        dtype=jnp.float32,
    )
    team = jnp.asarray(
        [
            [TEAM_SECURITY, TEAM_SECURITY],
            [TEAM_SECURITY, TEAM_INSURGENT],
        ],
        dtype=jnp.int8,
    )
    agents = state.agents._replace(
        pos=pos,
        alive=jnp.ones((2, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 2), dtype=jnp.bool_),
        on_ground=jnp.ones((2, 2), dtype=jnp.bool_),
        team=team,
    )
    nxt = step_movement(agents, idle_move_action(2, 2), tables, config)
    teammate_gap = float(jnp.linalg.norm(nxt.pos[0, 0, :2] - nxt.pos[0, 1, :2]))
    enemy_gap = float(jnp.linalg.norm(nxt.pos[1, 0, :2] - nxt.pos[1, 1, :2]))
    assert teammate_gap < 2.0 * HULL_HALF_WIDTH - 10.0
    assert enemy_gap >= 2.0 * HULL_HALF_WIDTH - 1e-2


def test_empty_zone_holds_progress_by_default_and_contested_majority_advances_clamped() -> None:
    assert ObjectiveRules().empty_decay_rate == 0.0
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(12), 4, caps)
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 150.0, 0.0]], dtype=jnp.float32)
    tables = _make_tables(caps, objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=1, capture_time=10.0, speedup_rate=0.25)

    # Lane 0: empty zone holds progress (0.5 -> 0.5).
    # Lane 1: 2 attackers vs 1 defender -> advances, clamped <= 0.999 when starting near cap.
    # Lane 2: 1 attacker vs 2 defenders -> defender majority pushes progress back.
    # Lane 3: 1 attacker vs 1 defender -> equal tie stalls progress.
    far = jnp.asarray([1000.0, 1000.0, 0.0], dtype=jnp.float32)
    in_z = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)
    pos = jnp.broadcast_to(far[None, None, :], (4, 4, 3)).copy()
    pos = pos.at[1, 0].set(in_z).at[1, 1].set(in_z).at[1, 2].set(in_z)
    pos = pos.at[2, 0].set(in_z).at[2, 2].set(in_z).at[2, 3].set(in_z)
    pos = pos.at[3, 0].set(in_z).at[3, 2].set(in_z)

    team = jnp.tile(
        jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8),
        (4, 1),
    )
    agents = state.agents._replace(
        pos=pos,
        alive=jnp.ones((4, 4), dtype=jnp.bool_),
        active_mask=jnp.ones((4, 4), dtype=jnp.bool_),
        team=team,
    )
    obj = state.objectives._replace(
        capture_progress=jnp.asarray([0.5, 0.995, 0.5, 0.5], dtype=jnp.float32),
    )
    out = step_objectives(agents, obj, jnp.zeros((4,), dtype=jnp.float32), tables, config, rules)

    assert np.isclose(float(out.objectives.capture_progress[0]), 0.5, atol=1e-6)
    assert float(out.objectives.capture_progress[1]) > 0.995
    assert float(out.objectives.capture_progress[1]) <= 0.999 + 1e-6
    assert bool(out.stage_captured[1]) is False
    assert float(out.objectives.capture_progress[2]) < 0.5
    assert np.isclose(float(out.objectives.capture_progress[3]), 0.5, atol=1e-6)


def test_capture_respawn_resets_full_life_state_and_perception() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(13), 1, caps)
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 150.0, 0.0],
            [400.0, 0.0, 0.0, 150.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    spawn_zones = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
            [[400.0, 0.0, 0.0], [600.0, 0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(caps, objective_zones=obj_zones, spawn_zones=spawn_zones, num_areas=4)
    rules = ObjectiveRules(num_stages=2, capture_time=10.0)

    # Agent 0 alive in capture zone; agent 1 dead with dirty stance/motor/weapon/perception state.
    pos = jnp.asarray(
        [[[0.0, 0.0, 0.0], [50.0, 50.0, 0.0], [900.0, 0.0, 0.0], [900.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    team = jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    dirty_motor = state.agents.motor._replace(
        lean=jnp.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=jnp.float32),
        lean_offsets=state.agents.motor.lean_offsets.at[0, 1].set(jnp.asarray([14.0, -11.0, 16.73])),
        eye_height=jnp.asarray([[64.0, 16.0, 64.0, 64.0]], dtype=jnp.float32),
        crouch_frac=jnp.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=jnp.float32),
        stance_timer=jnp.asarray([[0.0, 0.5, 0.0, 0.0]], dtype=jnp.float32),
        prone_cooldown=jnp.asarray([[0.0, 0.8, 0.0, 0.0]], dtype=jnp.float32),
        sprint_time=jnp.asarray([[0.0, 2.0, 0.0, 0.0]], dtype=jnp.float32),
        slide_ticks=jnp.asarray([[0, 4, 0, 0]], dtype=jnp.int16),
        stamina_max=jnp.full((1, 4), 90.0, dtype=jnp.float32),
        weapon_ready_timer=jnp.asarray([[0.0, 0.25, 0.0, 0.0]], dtype=jnp.float32),
    )
    dirty_weapon = state.agents.weapon._replace(
        weapon_id=jnp.zeros((1, 4), dtype=jnp.int32),
        sights_up=jnp.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=jnp.float32),
        recoil_pitch=jnp.asarray([[0.0, 4.0, 0.0, 0.0]], dtype=jnp.float32),
        recoil_yaw=jnp.asarray([[0.0, 2.0, 0.0, 0.0]], dtype=jnp.float32),
        spread=jnp.asarray([[0.035, 0.25, 0.035, 0.035]], dtype=jnp.float32),
        bipod_deployed=jnp.asarray([[False, True, False, False]], dtype=jnp.bool_),
    )
    agents = state.agents._replace(
        pos=pos,
        stance=jnp.asarray([[STANCE_STAND, STANCE_PRONE, STANCE_STAND, STANCE_STAND]], dtype=jnp.int8),
        health=jnp.asarray([[100.0, 0.0, 100.0, 100.0]], dtype=jnp.float32),
        alive=jnp.asarray([[True, False, True, True]], dtype=jnp.bool_),
        active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
        stamina=jnp.asarray([[90.0, 5.0, 90.0, 90.0]], dtype=jnp.float32),
        on_ladder=jnp.asarray([[False, True, False, False]], dtype=jnp.bool_),
        area_idx=jnp.zeros((1, 4), dtype=jnp.int32),
        team=team,
        motor=dirty_motor,
        weapon=dirty_weapon,
    )
    dirty_perc = state.perception._replace(
        blind_ticks=jnp.asarray([[0, 12, 0, 0]], dtype=jnp.int16),
        deaf_ticks=jnp.asarray([[0, 18, 0, 0]], dtype=jnp.int16),
        suppression=jnp.asarray([[0.0, 75.0, 0.0, 0.0]], dtype=jnp.float32),
    )
    obj = state.objectives._replace(capture_progress=jnp.asarray([0.995], dtype=jnp.float32))

    out = step_objectives(
        agents,
        obj,
        jnp.zeros((1,), dtype=jnp.float32),
        tables,
        config,
        rules,
        perception=dirty_perc,
    )
    assert bool(out.stage_captured[0]) is True
    assert bool(out.agents.alive[0, 1]) is True
    assert int(out.agents.stance[0, 1]) == STANCE_STAND
    assert np.isclose(float(out.agents.stamina[0, 1]), 90.0)
    assert bool(out.agents.on_ladder[0, 1]) is False
    # Stage 1 attacker spawn is [400, 0, 0], matching area 2.
    assert int(out.agents.area_idx[0, 1]) == 2
    assert np.isclose(float(out.agents.motor.eye_height[0, 1]), STAND_EYE_HEIGHT)
    assert float(out.agents.motor.lean[0, 1]) == 0.0
    assert np.allclose(np.asarray(out.agents.motor.lean_offsets[0, 1]), 0.0)
    assert float(out.agents.motor.crouch_frac[0, 1]) == 0.0
    assert float(out.agents.motor.stance_timer[0, 1]) == 0.0
    assert float(out.agents.motor.sprint_time[0, 1]) == 0.0
    assert int(out.agents.motor.slide_ticks[0, 1]) == 0
    assert float(out.agents.motor.weapon_ready_timer[0, 1]) == 0.0
    assert float(out.agents.weapon.sights_up[0, 1]) == 0.0
    assert float(out.agents.weapon.recoil_pitch[0, 1]) == 0.0
    assert float(out.agents.weapon.recoil_yaw[0, 1]) == 0.0
    assert np.isclose(float(out.agents.weapon.spread[0, 1]), float(default_ballistics_tables().spread_hip[0]))
    assert bool(out.agents.weapon.bipod_deployed[0, 1]) is False
    assert out.perception is not None
    assert int(out.perception.blind_ticks[0, 1]) == 0
    assert int(out.perception.deaf_ticks[0, 1]) == 0
    assert float(out.perception.suppression[0, 1]) == 0.0


def test_grenade_gravity_launch_height_and_movement_throw_refusal() -> None:
    assert DEFAULT_GRAVITY == 680.0
    assert np.isclose(float(default_explosives_tables().gravity), 680.0)

    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, max_bounce_substeps=1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(14), 1, caps)
    tables = _make_tables(caps)
    et_zero_g = default_explosives_tables()._replace(gravity=jnp.asarray(0.0, dtype=jnp.float32))
    tables_zero_g = tables._replace(explosive_tables=et_zero_g)

    # Launch height tracks stance eye height (stand=64, crouch=44, prone=18).
    agents_heights = state.agents._replace(
        pos=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_STAND, STANCE_CROUCH, STANCE_PRONE, STANCE_STAND]], dtype=jnp.int8),
        alive=jnp.asarray([[True, True, True, False]], dtype=jnp.bool_),
        active_mask=jnp.asarray([[True, True, True, False]], dtype=jnp.bool_),
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
    )
    throw_all = OrdnanceAction(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_FRAG, ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.broadcast_to(jnp.asarray([100.0, 0.0, 0.0], dtype=jnp.float32)[None, None, :], (1, 4, 3)),
        detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    out_h = step_explosives(
        jax.random.PRNGKey(15), agents_heights, state.perception, state.world, throw_all, tables_zero_g, config
    )
    assert np.isclose(float(out_h.world.ordnance_pos[0, 0, 2]), 64.0, atol=1e-4)
    assert np.isclose(float(out_h.world.ordnance_pos[0, 1, 2]), 44.0, atol=1e-4)
    assert np.isclose(float(out_h.world.ordnance_pos[0, 2, 2]), 18.0, atol=1e-4)

    # Sprinting (agent 0), sliding (agent 1), and ladder-climbing (agent 2) refuse throws.
    blocked_motor = state.agents.motor._replace(
        sprint_time=jnp.asarray([[0.5, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        slide_ticks=jnp.asarray([[0, 3, 0, 0]], dtype=jnp.int16),
    )
    agents_blocked = agents_heights._replace(
        on_ladder=jnp.asarray([[False, False, True, False]], dtype=jnp.bool_),
        motor=blocked_motor,
    )
    out_blocked = step_explosives(
        jax.random.PRNGKey(16), agents_blocked, state.perception, state.world, throw_all, tables, config
    )
    assert not bool(jnp.any(out_blocked.world.ordnance_active))
    assert np.array_equal(np.asarray(out_blocked.agents.frag_stock[0, :3]), np.asarray([2, 2, 2], dtype=np.int16))
    assert np.allclose(np.asarray(out_blocked.agents.throw_busy_timer[0, :3]), 0.0)
