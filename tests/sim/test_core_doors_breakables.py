"""Tests for dynamic doors and breakable windows/crates in the unified simulator core."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import mapgen.sim.core.doors as doors_mod
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    CLOSED_DOOR_DAMAGE_SCALE,
    DEFAULT_BREAKABLE_CRATE_HP,
    DEFAULT_BREAKABLE_WINDOW_HP,
    DOOR_INTERACT_RANGE,
    INTACT_CRATE_DAMAGE_SCALE,
    BucketCaps,
    CombatAction,
    MoveAction,
    OrdnanceAction,
    SimAction,
    SimConfig,
    SimStaticTables,
    idle_move_action,
    idle_sim_action,
    init_empty_state,
    map_spec_from_simmap,
    sim_reset,
    sim_step,
    step_ballistics,
    step_doors_and_breakables,
    step_explosives,
    step_movement,
    step_perception,
)
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.explosives import ORD_FRAG, default_explosives_tables
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, SimObjective, SimStage, SimZone

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
}


def _zero_spread_ballistics(base_damage: float = 40.0) -> BallisticsTables:
    """Build deterministic zero-spread, zero-recoil weapon tables for exact damage assertions."""
    base = default_ballistics_tables()
    return base._replace(
        base_damage=jnp.asarray([base_damage], dtype=jnp.float32),
        min_damage=jnp.asarray([base_damage], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 1.0, 1.0]], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
    )


def _make_tables(
    caps: BucketCaps,
    *,
    door_bounds: jax.Array | None = None,
    door_valid: jax.Array | None = None,
    door_player_openable: jax.Array | None = None,
    breakable_bounds: jax.Array | None = None,
    breakable_kind: jax.Array | None = None,
    breakable_valid: jax.Array | None = None,
    weapon_tables: BallisticsTables | None = None,
    objective_zones: jax.Array | None = None,
) -> SimStaticTables:
    """Build minimal static tables with optional doors and breakables."""
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([300.0, 0.0, 0.0], dtype=jnp.float32))
    num_doors = 0 if door_valid is None else int(jnp.sum(door_valid.astype(jnp.int32)))
    num_brk = 0 if breakable_valid is None else int(jnp.sum(breakable_valid.astype(jnp.int32)))
    return SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(num_doors, dtype=jnp.int32),
        num_breakables=jnp.asarray(num_brk, dtype=jnp.int32),
        weapon_tables=_zero_spread_ballistics() if weapon_tables is None else weapon_tables,
        explosive_tables=default_explosives_tables(),
        objective_zones=objective_zones,
        door_bounds=door_bounds,
        door_valid=door_valid,
        door_player_openable=door_player_openable,
        breakable_bounds=breakable_bounds,
        breakable_kind=breakable_kind,
        breakable_valid=breakable_valid,
    )


def _single_box_table(
    caps_len: int,
    box: tuple[float, float, float, float, float, float],
) -> tuple[jax.Array, jax.Array]:
    """Place one valid axis-aligned box in slot 0 of a padded table."""
    bounds = jnp.zeros((caps_len, 6), dtype=jnp.float32).at[0].set(jnp.asarray(box, dtype=jnp.float32))
    valid = jnp.zeros((caps_len,), dtype=jnp.bool_).at[0].set(True)
    return bounds, valid


def _facing_pair_state(
    config: SimConfig,
    tables: SimStaticTables,
    *,
    batch_size: int = 1,
    x0: float = 0.0,
    x1: float = 200.0,
) -> Any:
    """Create a state with two living opposing agents facing each other along +X / -X."""
    state = init_empty_state(jax.random.key(0), batch_size, config.caps)
    pos = jnp.zeros((batch_size, 2, 3), dtype=jnp.float32)
    pos = pos.at[:, 0, 0].set(x0)
    pos = pos.at[:, 1, 0].set(x1)
    agents = state.agents._replace(
        pos=pos,
        yaw=jnp.broadcast_to(jnp.asarray([0.0, 180.0], dtype=jnp.float32), (batch_size, 2)),
        pitch=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        health=jnp.full((batch_size, 2), FULL_HEALTH, dtype=jnp.float32),
        alive=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, 2), dtype=jnp.bool_),
        team=jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch_size, 2)),
        area_idx=jnp.broadcast_to(jnp.asarray([0, 1], dtype=jnp.int32), (batch_size, 2)),
        motor=state.agents.motor._replace(eye_height=jnp.full((batch_size, 2), 64.0, dtype=jnp.float32)),
        weapon=state.agents.weapon._replace(
            weapon_id=jnp.zeros((batch_size, 2), dtype=jnp.int32),
            ammo_in_clip=jnp.full((batch_size, 2), 30, dtype=jnp.int16),
            ammo_reserve=jnp.full((batch_size, 2), 90, dtype=jnp.int16),
            spread=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        ),
    )
    del tables
    return state._replace(agents=agents)


def _walk_plus_x(batch_size: int = 1, num_agents: int = 2) -> MoveAction:
    move = idle_move_action(batch_size, num_agents)
    move_xy = jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32).at[:, 0, 0].set(1.0)
    return move._replace(move_xy=move_xy)


def _fire_agent0(batch_size: int = 1, num_agents: int = 2) -> CombatAction:
    fire = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_).at[:, 0].set(True)
    return CombatAction(
        fire=fire,
        reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), -1, dtype=jnp.int8),
        sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitive_names(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitive_names(item))
    return names


def _assert_no_64bit_leaves(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is None or jnp.issubdtype(dtype, jax.dtypes.prng_key):
            continue
        assert np.dtype(dtype) not in FORBIDDEN_64BIT_DTYPES, f"unexpected 64-bit dtype: {dtype}"


def test_doors_module_has_no_import_time_jax_arrays() -> None:
    for name, value in vars(doors_mod).items():
        assert not isinstance(value, jax.Array), f"unexpected module-level JAX array: {name}"


def test_closed_door_blocks_sight_attenuates_bullets_and_blocks_movement_until_opened() -> None:
    caps = BucketCaps(agents=2, doors=16, breakables=16, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    door_bounds, door_valid = _single_box_table(caps.doors, (95.0, -40.0, 0.0, 105.0, 40.0, 96.0))
    tables = _make_tables(caps, door_bounds=door_bounds, door_valid=door_valid)
    state = _facing_pair_state(config, tables, x0=0.0, x1=200.0)

    # Sight: closed door blocks line of sight; opening reveals immediately (no held-look lag).
    perc_closed = step_perception(jax.random.key(1), state.agents, state.perception, state.world, tables, config)
    assert not bool(perc_closed.sight_matrix[0, 0, 1])
    assert not bool(perc_closed.sight_matrix[0, 1, 0])

    world_open = state.world._replace(door_open=state.world.door_open.at[:, 0].set(True))
    perc_open = step_perception(jax.random.key(2), state.agents, perc_closed, world_open, tables, config)
    assert bool(perc_open.sight_matrix[0, 0, 1])
    assert bool(perc_open.sight_matrix[0, 1, 0])

    # Ballistics: closed door attenuates damage (0.5x); open door deals full 1.0x damage.
    forced_sight = state.perception._replace(sight_matrix=jnp.ones((1, 2, 2), dtype=jnp.bool_))
    shot_closed = step_ballistics(
        jax.random.key(3), state.agents, forced_sight, _fire_agent0(), tables, config, world=state.world
    )
    shot_open = step_ballistics(
        jax.random.key(3), state.agents, forced_sight, _fire_agent0(), tables, config, world=world_open
    )
    assert float(shot_closed.damage_dealt[0, 0]) == 40.0 * CLOSED_DOOR_DAMAGE_SCALE
    assert float(shot_open.damage_dealt[0, 0]) == 40.0

    # Movement: agent positioned before the closed door cannot walk past x=95; once open, walks straight through.
    near_agents = state.agents._replace(
        pos=state.agents.pos.at[0, 0, 0].set(70.0),
        vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
    )
    ag_closed = near_agents
    ag_open = near_agents
    move_act = _walk_plus_x()
    for _ in range(12):
        ag_closed = step_movement(ag_closed, move_act, tables, config, world=state.world)
        ag_open = step_movement(ag_open, move_act, tables, config, world=world_open)
    assert float(ag_closed.pos[0, 0, 0]) < 95.0
    assert float(ag_open.pos[0, 0, 0]) > 120.0


def test_door_opens_on_alive_agent_proximity_or_stage_advance() -> None:
    caps = BucketCaps(agents=2, doors=16, breakables=16, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    door_bounds, door_valid = _single_box_table(caps.doors, (95.0, -40.0, 0.0, 105.0, 40.0, 96.0))
    tables = _make_tables(caps, door_bounds=door_bounds, door_valid=door_valid)
    state = _facing_pair_state(config, tables, batch_size=2, x0=0.0, x1=400.0)

    # Lane 0 far away, lane 1 within DOOR_INTERACT_RANGE.
    pos = state.agents.pos.at[0, 0, 0].set(-150.0).at[1, 0, 0].set(95.0 - DOOR_INTERACT_RANGE * 0.5)
    near_agents = state.agents._replace(pos=pos)
    updated_world = step_doors_and_breakables(near_agents, state.world, tables)
    assert not bool(updated_world.door_open[0, 0])
    assert bool(updated_world.door_open[1, 0])

    # Dead agent standing right beside the door does NOT open it.
    dead_agents = state.agents._replace(
        pos=state.agents.pos.at[:, 0, 0].set(80.0),
        alive=jnp.zeros((2, 2), dtype=jnp.bool_),
    )
    dead_world = step_doors_and_breakables(dead_agents, state.world, tables)
    assert not bool(jnp.any(dead_world.door_open))

    # Stage advance opens doors for the advancing lane only.
    stage_world = step_doors_and_breakables(
        state.agents._replace(pos=state.agents.pos.at[:, 0, 0].set(-200.0)),
        state.world,
        tables,
        stage_advanced=jnp.asarray([True, False], dtype=jnp.bool_),
    )
    assert bool(stage_world.door_open[0, 0])
    assert not bool(stage_world.door_open[1, 0])


def test_intact_window_allows_sight_blocks_move_and_breaks_from_bullets_or_blast() -> None:
    caps = BucketCaps(agents=2, doors=16, breakables=16, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    brk_bounds, brk_valid = _single_box_table(caps.breakables, (95.0, -40.0, 24.0, 105.0, 40.0, 96.0))
    brk_kind = jnp.zeros((caps.breakables,), dtype=jnp.int8).at[0].set(jnp.int8(BREAKABLE_WINDOW))
    tables = _make_tables(
        caps,
        breakable_bounds=brk_bounds,
        breakable_kind=brk_kind,
        breakable_valid=brk_valid,
        weapon_tables=_zero_spread_ballistics(base_damage=12.0),
    )
    state = _facing_pair_state(config, tables, x0=70.0, x1=250.0)
    intact_hp = jnp.zeros((1, caps.breakables), dtype=jnp.float32).at[0, 0].set(DEFAULT_BREAKABLE_WINDOW_HP)
    world_intact = state.world._replace(breakable_hp=intact_hp)

    # Intact glass window allows sight between opposing agents.
    perc = step_perception(jax.random.key(1), state.agents, state.perception, world_intact, tables, config)
    assert bool(perc.sight_matrix[0, 0, 1])

    # Intact window blocks movement.
    ag_blocked = state.agents
    for _ in range(12):
        ag_blocked = step_movement(ag_blocked, _walk_plus_x(), tables, config, world=world_intact)
    assert float(ag_blocked.pos[0, 0, 0]) < 95.0

    # Shooting with NO enemy alive behind the window still damages and breaks it (12 * 2 >= 20 HP).
    solo_agents = state.agents._replace(alive=jnp.asarray([[True, False]], dtype=jnp.bool_))
    world_shot = world_intact
    for tick in range(2):
        out = step_ballistics(
            jax.random.key(10 + tick),
            solo_agents._replace(weapon=solo_agents.weapon._replace(fire_cooldown=jnp.zeros((1, 2), jnp.float32))),
            perc,
            _fire_agent0(),
            tables,
            config,
            world=world_shot,
        )
        world_shot = step_doors_and_breakables(
            out.agents,
            world_shot,
            tables,
            bullet_breakable_damage=out.breakable_damage,
        )
    assert float(world_shot.breakable_hp[0, 0]) == 0.0

    # Once broken, agent walks cleanly straight through the broken window.
    ag_through = state.agents
    for _ in range(12):
        ag_through = step_movement(ag_through, _walk_plus_x(), tables, config, world=world_shot)
    assert float(ag_through.pos[0, 0, 0]) > 120.0

    # Window also lets full 1.0x bullet damage reach an enemy behind it while intact.
    target_shot = step_ballistics(
        jax.random.key(20), state.agents, perc, _fire_agent0(), tables, config, world=world_intact
    )
    assert float(target_shot.damage_dealt[0, 0]) == 12.0
    assert target_shot.breakable_damage is not None
    assert float(target_shot.breakable_damage[0, 0]) == 12.0

    # Explosive frag detonation next to an intact window breaks it to HP 0.
    world_grenade = world_intact._replace(
        ordnance_active=world_intact.ordnance_active.at[0, 0].set(True),
        ordnance_pos=world_intact.ordnance_pos.at[0, 0].set(jnp.asarray([100.0, 0.0, 48.0], dtype=jnp.float32)),
        ordnance_kind=world_intact.ordnance_kind.at[0, 0].set(jnp.int8(ORD_FRAG)),
        ordnance_fuse=world_intact.ordnance_fuse.at[0, 0].set(jnp.int16(1)),
        ordnance_owner=world_intact.ordnance_owner.at[0, 0].set(jnp.int16(0)),
    )
    idle_ord = OrdnanceAction(
        throw_kind=jnp.zeros((1, 2), dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 2), dtype=jnp.bool_),
    )
    expl_out = step_explosives(
        jax.random.key(30), state.agents, state.perception, world_grenade, idle_ord, tables, config
    )
    assert expl_out.breakable_damage is not None
    assert float(expl_out.breakable_damage[0, 0]) > DEFAULT_BREAKABLE_WINDOW_HP
    world_blasted = step_doors_and_breakables(
        expl_out.agents, expl_out.world, tables, blast_breakable_damage=expl_out.breakable_damage
    )
    assert float(world_blasted.breakable_hp[0, 0]) == 0.0


def test_intact_crate_blocks_sight_movement_and_attenuates_until_broken() -> None:
    caps = BucketCaps(agents=2, doors=16, breakables=16, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    brk_bounds, brk_valid = _single_box_table(caps.breakables, (95.0, -40.0, 0.0, 105.0, 40.0, 96.0))
    brk_kind = jnp.zeros((caps.breakables,), dtype=jnp.int8).at[0].set(jnp.int8(BREAKABLE_CRATE))
    tables = _make_tables(
        caps,
        breakable_bounds=brk_bounds,
        breakable_kind=brk_kind,
        breakable_valid=brk_valid,
        weapon_tables=_zero_spread_ballistics(base_damage=40.0),
    )
    state = _facing_pair_state(config, tables, x0=70.0, x1=250.0)
    intact_hp = jnp.zeros((1, caps.breakables), dtype=jnp.float32).at[0, 0].set(DEFAULT_BREAKABLE_CRATE_HP)
    world_intact = state.world._replace(breakable_hp=intact_hp)

    # Intact crate blocks sight, attenuates bullets, and blocks movement.
    perc_intact = step_perception(jax.random.key(1), state.agents, state.perception, world_intact, tables, config)
    assert not bool(perc_intact.sight_matrix[0, 0, 1])

    forced_sight = state.perception._replace(sight_matrix=jnp.ones((1, 2, 2), dtype=jnp.bool_))
    shot_intact = step_ballistics(
        jax.random.key(2), state.agents, forced_sight, _fire_agent0(), tables, config, world=world_intact
    )
    assert float(shot_intact.damage_dealt[0, 0]) == 40.0 * INTACT_CRATE_DAMAGE_SCALE
    assert shot_intact.breakable_damage is not None
    assert float(shot_intact.breakable_damage[0, 0]) == 40.0

    ag_intact = state.agents
    for _ in range(12):
        ag_intact = step_movement(ag_intact, _walk_plus_x(), tables, config, world=world_intact)
    assert float(ag_intact.pos[0, 0, 0]) < 95.0

    # Break the crate and verify sight, 1.0x bullet damage, and movement all open immediately.
    world_broken = state.world._replace(breakable_hp=jnp.zeros((1, caps.breakables), dtype=jnp.float32))
    perc_broken = step_perception(jax.random.key(3), state.agents, perc_intact, world_broken, tables, config)
    assert bool(perc_broken.sight_matrix[0, 0, 1])

    shot_broken = step_ballistics(
        jax.random.key(4), state.agents, perc_broken, _fire_agent0(), tables, config, world=world_broken
    )
    assert float(shot_broken.damage_dealt[0, 0]) == 40.0

    ag_broken = state.agents
    for _ in range(12):
        ag_broken = step_movement(ag_broken, _walk_plus_x(), tables, config, world=world_broken)
    assert float(ag_broken.pos[0, 0, 0]) > 120.0


def test_map_bridge_packs_doors_and_breakables_and_leaves_absent_none() -> None:
    areas = (
        SimArea(
            id=1,
            center=(100.0, 100.0, 0.0),
            attributes=0,
            corners=((0.0, 0.0, 0.0), (200.0, 0.0, 0.0), (200.0, 200.0, 0.0), (0.0, 200.0, 0.0)),
            place="a",
        ),
        SimArea(
            id=2,
            center=(300.0, 100.0, 0.0),
            attributes=0,
            corners=((200.0, 0.0, 0.0), (400.0, 0.0, 0.0), (400.0, 200.0, 0.0), (200.0, 200.0, 0.0)),
            place="b",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=200.0, seconds=1.0, kind="walk"),
    )
    vis = np.full((2, 1), 0xC0, dtype=np.uint8)
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=(300.0, 100.0, 0.0), nav_areas=(2,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((100.0, 100.0, 0.0),), nav_areas=(1,)),
            defender_spawn=SimZone(
                name="def", team=TEAM_INSURGENT, spawn_points=((300.0, 100.0, 0.0),), nav_areas=(2,)
            ),
        ),
    )

    empty_map = SimMap(
        map_name="empty", attacking_team=TEAM_SECURITY, areas=areas, edges=edges, visibility=vis, stages=stages
    )
    spec_empty = map_spec_from_simmap(empty_map, num_agents=2, num_rays=0)
    assert spec_empty.tables.door_bounds is None
    assert spec_empty.tables.door_player_openable is None
    assert spec_empty.tables.breakable_bounds is None

    doors = (
        SimDoor(
            entity=1,
            kind="door",
            mins=(195.0, 60.0, 0.0),
            maxs=(205.0, 140.0, 96.0),
            opening_mode="touch",
            locked=False,
            closed=True,
            crossings=((1, 2),),
        ),
        SimDoor(
            entity=2,
            kind="breakable",
            mins=(250.0, 60.0, 24.0),
            maxs=(260.0, 140.0, 96.0),
            opening_mode="none",
            locked=False,
            closed=True,
            crossings=((1, 2),),
            glass=True,
        ),
        SimDoor(
            entity=3,
            kind="breakable",
            mins=(280.0, 60.0, 0.0),
            maxs=(300.0, 140.0, 80.0),
            opening_mode="none",
            locked=False,
            closed=True,
            crossings=(),
            glass=False,
        ),
    )
    door_map = SimMap(
        map_name="with_doors",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=vis,
        stages=stages,
        doors=doors,
    )
    spec_doors = map_spec_from_simmap(door_map, num_agents=2, num_rays=0)
    assert spec_doors.tables.door_bounds is not None
    assert spec_doors.tables.door_valid is not None
    assert spec_doors.tables.door_player_openable is not None
    assert int(jnp.sum(spec_doors.tables.door_valid.astype(jnp.int32))) == 1
    assert bool(spec_doors.tables.door_player_openable[0])
    assert not bool(spec_doors.tables.door_player_openable[1])
    assert spec_doors.tables.breakable_bounds is not None
    assert spec_doors.tables.breakable_kind is not None
    assert spec_doors.tables.breakable_valid is not None
    assert int(jnp.sum(spec_doors.tables.breakable_valid.astype(jnp.int32))) == 2
    assert int(spec_doors.tables.breakable_kind[0]) == BREAKABLE_WINDOW
    assert int(spec_doors.tables.breakable_kind[1]) == BREAKABLE_CRATE


def test_backward_compat_none_tables_and_jit_parity_without_forbidden_primitives() -> None:
    caps = BucketCaps(agents=2, doors=16, breakables=16, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    tables_none = _make_tables(caps)
    state_none, _ = sim_reset(jax.random.key(0), tables_none, config, batch_size=2)
    assert jnp.all(state_none.world.breakable_hp == 0.0)
    world_same = step_doors_and_breakables(state_none.agents, state_none.world, tables_none)
    assert world_same is state_none.world

    door_bounds, door_valid = _single_box_table(caps.doors, (95.0, -40.0, 0.0, 105.0, 40.0, 96.0))
    brk_bounds, brk_valid = _single_box_table(caps.breakables, (145.0, -40.0, 24.0, 155.0, 40.0, 96.0))
    brk_kind = jnp.zeros((caps.breakables,), dtype=jnp.int8).at[0].set(jnp.int8(BREAKABLE_WINDOW))
    tables_dyn = _make_tables(
        caps,
        door_bounds=door_bounds,
        door_valid=door_valid,
        breakable_bounds=brk_bounds,
        breakable_kind=brk_kind,
        breakable_valid=brk_valid,
    )
    state_dyn, _ = sim_reset(jax.random.key(1), tables_dyn, config, batch_size=2)
    assert float(state_dyn.world.breakable_hp[0, 0]) == DEFAULT_BREAKABLE_WINDOW_HP
    assert float(state_dyn.world.breakable_hp[0, 1]) == 0.0

    action = SimAction(
        move=_walk_plus_x(batch_size=2, num_agents=2),
        combat=_fire_agent0(batch_size=2, num_agents=2),
        ordnance=idle_sim_action(2, 2).ordnance,
    )
    key = jax.random.key(42)

    jaxpr = jax.make_jaxpr(lambda k, s, a: sim_step(k, s, a, tables_dyn, config))(key, state_dyn, action)
    primitives = _collect_primitive_names(jaxpr)
    assert primitives.isdisjoint(FORBIDDEN_PRIMITIVES), (
        f"forbidden primitives found: {primitives & FORBIDDEN_PRIMITIVES}"
    )

    with jax.disable_jit():
        eager_state, eager_out = sim_step(key, state_dyn, action, tables_dyn, config)
    jit_state, jit_out = jax.jit(lambda k, s, a: sim_step(k, s, a, tables_dyn, config))(key, state_dyn, action)

    _assert_no_64bit_leaves(jit_state)
    _assert_no_64bit_leaves(jit_out)
    for e_leaf, j_leaf in zip(
        jax.tree_util.tree_leaves(eager_state),
        jax.tree_util.tree_leaves(jit_state),
        strict=True,
    ):
        if jnp.issubdtype(e_leaf.dtype, jax.dtypes.prng_key):
            np.testing.assert_array_equal(
                np.asarray(jax.random.key_data(e_leaf)),
                np.asarray(jax.random.key_data(j_leaf)),
            )
        else:
            np.testing.assert_allclose(np.asarray(e_leaf), np.asarray(j_leaf), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(eager_out.obs), np.asarray(jit_out.obs), rtol=1e-5, atol=1e-5)


def test_map_bridge_sets_door_player_openable_by_mode_and_lock() -> None:
    areas = (
        SimArea(
            id=1,
            center=(100.0, 100.0, 0.0),
            attributes=0,
            corners=((0.0, 0.0, 0.0), (200.0, 0.0, 0.0), (200.0, 200.0, 0.0), (0.0, 200.0, 0.0)),
            place="a",
        ),
        SimArea(
            id=2,
            center=(300.0, 100.0, 0.0),
            attributes=0,
            corners=((200.0, 0.0, 0.0), (400.0, 0.0, 0.0), (400.0, 200.0, 0.0), (200.0, 200.0, 0.0)),
            place="b",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=200.0, seconds=1.0, kind="walk"),
    )
    vis = np.full((2, 1), 0xC0, dtype=np.uint8)
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=(300.0, 100.0, 0.0), nav_areas=(2,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((100.0, 100.0, 0.0),), nav_areas=(1,)),
            defender_spawn=SimZone(
                name="def", team=TEAM_INSURGENT, spawn_points=((300.0, 100.0, 0.0),), nav_areas=(2,)
            ),
        ),
    )
    doors = (
        SimDoor(
            entity=1,
            kind="door",
            mins=(195.0, 60.0, 0.0),
            maxs=(205.0, 140.0, 96.0),
            opening_mode="touch",
            locked=False,
            closed=True,
            crossings=((1, 2),),
        ),
        SimDoor(
            entity=2,
            kind="door",
            mins=(215.0, 60.0, 0.0),
            maxs=(225.0, 140.0, 96.0),
            opening_mode="use",
            locked=False,
            closed=True,
            crossings=((1, 2),),
        ),
        SimDoor(
            entity=3,
            kind="door",
            mins=(235.0, 60.0, 0.0),
            maxs=(245.0, 140.0, 96.0),
            opening_mode="none",
            locked=False,
            closed=True,
            crossings=((1, 2),),
        ),
        SimDoor(
            entity=4,
            kind="door",
            mins=(255.0, 60.0, 0.0),
            maxs=(265.0, 140.0, 96.0),
            opening_mode="touch",
            locked=True,
            closed=True,
            crossings=((1, 2),),
        ),
        SimDoor(
            entity=5,
            kind="door",
            mins=(275.0, 60.0, 0.0),
            maxs=(285.0, 140.0, 96.0),
            opening_mode="use",
            locked=True,
            closed=True,
            crossings=((1, 2),),
        ),
    )
    sim_map = SimMap(
        map_name="door_modes",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=vis,
        stages=stages,
        doors=doors,
    )
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0)
    assert spec.tables.door_valid is not None
    assert spec.tables.door_player_openable is not None
    np.testing.assert_array_equal(
        np.asarray(spec.tables.door_valid[:6]),
        np.asarray([True, True, True, True, True, False]),
    )
    np.testing.assert_array_equal(
        np.asarray(spec.tables.door_player_openable[:6]),
        np.asarray([True, True, False, False, False, False]),
    )


def test_non_openable_doors_stay_closed_and_blocking_while_openable_doors_open() -> None:
    caps = BucketCaps(agents=2, doors=16, breakables=16, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    door_bounds = jnp.zeros((caps.doors, 6), dtype=jnp.float32)
    door_bounds = door_bounds.at[0].set(jnp.asarray((95.0, -40.0, 0.0, 105.0, 40.0, 96.0), dtype=jnp.float32))
    door_bounds = door_bounds.at[1].set(jnp.asarray((95.0, 100.0, 0.0, 105.0, 180.0, 96.0), dtype=jnp.float32))
    door_valid = jnp.zeros((caps.doors,), dtype=jnp.bool_).at[0].set(True).at[1].set(True)
    door_openable = jnp.zeros((caps.doors,), dtype=jnp.bool_).at[0].set(False).at[1].set(True)
    tables = _make_tables(
        caps,
        door_bounds=door_bounds,
        door_valid=door_valid,
        door_player_openable=door_openable,
    )
    state = _facing_pair_state(config, tables, batch_size=2, x0=70.0, x1=200.0)

    # Living player within DOOR_INTERACT_RANGE of the non-openable door (slot 0) cannot open it.
    world_near_locked = step_doors_and_breakables(state.agents, state.world, tables)
    assert not bool(jnp.any(world_near_locked.door_open[:, 0]))
    assert not bool(jnp.any(world_near_locked.door_open[:, 1]))

    # Living player within range of the openable door (slot 1) opens slot 1 only.
    near_openable = state.agents._replace(pos=state.agents.pos.at[:, 0, 1].set(140.0))
    world_near_openable = step_doors_and_breakables(near_openable, state.world, tables)
    assert not bool(jnp.any(world_near_openable.door_open[:, 0]))
    assert bool(jnp.all(world_near_openable.door_open[:, 1]))

    # Stage advance opens the openable door (slot 1) on the advancing lane, never the non-openable door (slot 0).
    world_stage = step_doors_and_breakables(
        state.agents,
        state.world,
        tables,
        stage_advanced=jnp.asarray([True, False], dtype=jnp.bool_),
    )
    assert not bool(jnp.any(world_stage.door_open[:, 0]))
    assert bool(world_stage.door_open[0, 1])
    assert not bool(world_stage.door_open[1, 1])

    # Non-openable door continues to block sight, attenuate bullets, and block movement after proximity + stage advance.
    perc = step_perception(jax.random.key(1), state.agents, state.perception, world_stage, tables, config)
    assert not bool(perc.sight_matrix[0, 0, 1])
    assert not bool(perc.sight_matrix[0, 1, 0])

    forced_sight = state.perception._replace(sight_matrix=jnp.ones((2, 2, 2), dtype=jnp.bool_))
    shot = step_ballistics(
        jax.random.key(2), state.agents, forced_sight, _fire_agent0(batch_size=2), tables, config, world=world_stage
    )
    assert float(shot.damage_dealt[0, 0]) == 40.0 * CLOSED_DOOR_DAMAGE_SCALE

    ag = state.agents
    move_act = _walk_plus_x(batch_size=2)
    for _ in range(12):
        ag = step_movement(ag, move_act, tables, config, world=world_stage)
    assert float(ag.pos[0, 0, 0]) < 95.0
