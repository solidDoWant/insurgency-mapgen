"""Unit and rollout invariant tests for spawn spacing and floor-height snapping in sim/core."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.map_bridge import map_spec_from_world
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
from mapgen.sim.core.state import (
    MAX_FLOOR_LAYERS,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    snap_pos_to_floor_z,
)
from mapgen.sim.core.step import idle_sim_action, sim_reset, sim_step
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix

MIN_BODY_SEP = 2.0 * float(HULL_HALF_WIDTH)


def _area(area_id: int, x0: float, y0: float, x1: float, y1: float, *, z: float) -> SimArea:
    return SimArea(
        id=area_id,
        center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), z),
        attributes=0,
        corners=((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)),
        place=f"room_{area_id}",
    )


def _build_two_room_map(
    *,
    att_points: tuple[tuple[float, float, float], ...],
    def_points: tuple[tuple[float, float, float], ...],
    floor_z: float = -992.0,
) -> SimMap:
    """Build a walkable two-room SimMap with configurable raw spawn points."""
    room_a = _area(1, 0.0, 0.0, 512.0, 512.0, z=floor_z)
    corridor = _area(2, 512.0, 192.0, 768.0, 320.0, z=floor_z)
    room_b = _area(3, 768.0, 0.0, 1280.0, 512.0, z=floor_z)
    areas = (room_a, corridor, room_b)
    edges = (
        SimEdge(source=1, target=2, distance=256.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=256.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=3, distance=256.0, seconds=1.0, kind="walk"),
        SimEdge(source=3, target=2, distance=256.0, seconds=1.0, kind="walk"),
    )
    sees = {a.id: [b.id for b in areas] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=(1024.0, 256.0, floor_z), nav_areas=(3,)),
        attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=att_points, nav_areas=(1,)),
        defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=def_points, nav_areas=(3,)),
    )
    return SimMap(
        map_name="spawn_spacing_test",
        areas=areas,
        edges=edges,
        visibility=vis,
        stages=(stage,),
        doors=(),
        attacking_team=TEAM_SECURITY,
    )


def _min_same_team_xy_dist(pos: np.ndarray, team: np.ndarray, target_team: int) -> float:
    mask = team == target_team
    pts = pos[mask, :2]
    n = int(pts.shape[0])
    assert n >= 2
    min_d = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            min_d = min(min_d, d)
    return min_d


def _sample_expected_floor_z(hull_grid: np.ndarray, xy: np.ndarray, ref_z: float) -> float:
    ix = int(np.floor(float(xy[0]) / CELL))
    iy = int(np.floor(float(xy[1]) / CELL))
    if hull_grid.ndim == 2:
        return float(hull_grid[ix, iy])
    col = hull_grid[:, ix, iy]
    finite = col[np.isfinite(col)]
    return float(finite[int(np.argmin(np.abs(finite - ref_z)))])


def test_sim_reset_no_same_team_spawn_overlap_with_and_without_spawn_points() -> None:
    floor_z = -992.0
    # Case 1: 8 distinct raw spawn points per team (floating 24u above floor).
    att_pts = tuple((96.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, floor_z + 24.0) for i in range(8))
    def_pts = tuple((864.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, floor_z + 28.0) for i in range(8))
    spec_multi = map_spec_from_world(
        _build_two_room_map(att_points=att_pts, def_points=def_pts, floor_z=floor_z),
        weapon_stats_doc=None,
        num_agents=16,
        num_rays=0,
    )
    state_multi, _ = sim_reset(jax.random.PRNGKey(1), spec_multi.tables, spec_multi.config, batch_size=2)
    for b in range(2):
        pos_b = np.asarray(state_multi.agents.pos[b])
        team_b = np.asarray(state_multi.agents.team[b])
        assert _min_same_team_xy_dist(pos_b, team_b, TEAM_SECURITY) >= MIN_BODY_SEP
        assert _min_same_team_xy_dist(pos_b, team_b, TEAM_INSURGENT) >= MIN_BODY_SEP

    # Case 2: Single raw spawn point per team triggers walkable ring/grid fallback spacing.
    spec_single = map_spec_from_world(
        _build_two_room_map(
            att_points=((256.0, 256.0, floor_z + 24.0),),
            def_points=((1024.0, 256.0, floor_z + 28.0),),
            floor_z=floor_z,
        ),
        weapon_stats_doc=None,
        num_agents=16,
        num_rays=0,
    )
    state_single, _ = sim_reset(jax.random.PRNGKey(2), spec_single.tables, spec_single.config, batch_size=1)
    pos_s = np.asarray(state_single.agents.pos[0])
    team_s = np.asarray(state_single.agents.team[0])
    assert _min_same_team_xy_dist(pos_s, team_s, TEAM_SECURITY) >= MIN_BODY_SEP
    assert _min_same_team_xy_dist(pos_s, team_s, TEAM_INSURGENT) >= MIN_BODY_SEP

    # Case 3: Legacy SimStaticTables without spawn_points (only spawn_zones) still spaces agents cleanly.
    legacy_tables = spec_single.tables._replace(spawn_points=None)
    state_legacy, _ = sim_reset(jax.random.PRNGKey(3), legacy_tables, spec_single.config, batch_size=1)
    pos_l = np.asarray(state_legacy.agents.pos[0])
    team_l = np.asarray(state_legacy.agents.team[0])
    assert _min_same_team_xy_dist(pos_l, team_l, TEAM_SECURITY) >= MIN_BODY_SEP
    assert _min_same_team_xy_dist(pos_l, team_l, TEAM_INSURGENT) >= MIN_BODY_SEP


def test_sim_reset_snaps_floating_spawns_to_floor_z_single_and_multi_storey() -> None:
    # Single-storey: raw spawn points sit 24-28u above floor_z; sim_reset must place agents on floor_z.
    floor_z = 355.0
    sim_map = _build_two_room_map(
        att_points=((256.0, 256.0, floor_z + 24.0),),
        def_points=((1024.0, 256.0, floor_z + 28.4),),
        floor_z=floor_z,
    )
    spec = map_spec_from_world(sim_map, weapon_stats_doc=None, num_agents=16, num_rays=0)
    state, _ = sim_reset(jax.random.PRNGKey(7), spec.tables, spec.config, batch_size=1)
    assert spec.tables.hull_grid is not None
    hull_np = np.asarray(spec.tables.hull_grid)
    pos_np = np.asarray(state.agents.pos[0])
    for i in range(pos_np.shape[0]):
        expected_z = _sample_expected_floor_z(hull_np, pos_np[i, :2], floor_z)
        assert abs(float(pos_np[i, 2]) - expected_z) <= 1e-3

    # Multi-storey: ground at z=0, second floor at z=128, roof at z=256 (64x64 cells = 512x512u at CELL=8).
    grid = np.full((MAX_FLOOR_LAYERS, 64, 64), np.float32(np.nan), dtype=np.float32)
    grid[0, :, :] = np.float32(0.0)
    grid[1, :, :] = np.float32(128.0)
    grid[2, :, :] = np.float32(256.0)
    # Cell (2, 2) has only a roof at z=256 (no ground floor).
    grid[:, 2, 2] = np.asarray([256.0, np.nan, np.nan, np.nan], dtype=np.float32)
    # Cell (3, 3) has only a deep pit at z=-200.
    grid[:, 3, 3] = np.asarray([-200.0, np.nan, np.nan, np.nan], dtype=np.float32)

    caps = BucketCaps(areas=64, edges=256, agents=4, rays=0)
    tables = SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.full((caps.edges,), -1, dtype=jnp.int32),
        edge_dst=jnp.full((caps.edges,), -1, dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(1, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        hull_grid=jnp.asarray(grid, dtype=jnp.float32),
        spawn_zones=jnp.asarray([[[160.0, 160.0, 24.0], [320.0, 320.0, 152.0]]], dtype=jnp.float32),
    )
    config = SimConfig(caps=caps, enable_rays=False)
    state_ms, _ = sim_reset(jax.random.PRNGKey(9), tables, config, batch_size=1)
    ms_pos = np.asarray(state_ms.agents.pos[0])
    # Attackers spawned at z=24 snap to ground floor z=0.0; defenders at z=152 snap to second floor z=128.0.
    assert np.all(np.abs(ms_pos[:2, 2] - 0.0) <= 1e-3)
    assert np.all(np.abs(ms_pos[2:, 2] - 128.0) <= 1e-3)

    # Never snap upward to a roof above or downward into a distant void/pit.
    edge_pts = jnp.asarray(
        [[[2.5 * CELL, 2.5 * CELL, 24.0], [3.5 * CELL, 3.5 * CELL, 24.0]]],
        dtype=jnp.float32,
    )
    snapped_edge = np.asarray(snap_pos_to_floor_z(edge_pts, tables))
    assert float(snapped_edge[0, 0, 2]) == 24.0
    assert float(snapped_edge[0, 1, 2]) == 24.0


def test_core_rollout_physics_invariants_over_thirty_ticks() -> None:
    floor_z = -992.0
    att_pts = tuple((96.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, floor_z + 24.0) for i in range(8))
    def_pts = tuple((864.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, floor_z + 28.0) for i in range(8))
    sim_map = _build_two_room_map(att_points=att_pts, def_points=def_pts, floor_z=floor_z)
    spec = map_spec_from_world(sim_map, weapon_stats_doc=None, num_agents=16, num_rays=0)
    assert spec.tables.hull_grid is not None
    hull_np = np.asarray(spec.tables.hull_grid)

    state, _ = sim_reset(jax.random.PRNGKey(42), spec.tables, spec.config, batch_size=1, rules=spec.rules)

    # Invariant 1: Zero spawn overlap on both teams at t = 0.
    pos0 = np.asarray(state.agents.pos[0])
    team0 = np.asarray(state.agents.team[0])
    assert _min_same_team_xy_dist(pos0, team0, TEAM_SECURITY) >= MIN_BODY_SEP
    assert _min_same_team_xy_dist(pos0, team0, TEAM_INSURGENT) >= MIN_BODY_SEP

    # Invariant 2: Zero spawn floating at t = 0.
    for i in range(pos0.shape[0]):
        expected_z = _sample_expected_floor_z(hull_np, pos0[i, :2], floor_z)
        assert abs(float(pos0[i, 2]) - expected_z) <= 1e-3

    # Run 30 ticks of sim_step with gentle forward motion; mark one agent per team dead halfway through.
    action = idle_sim_action(1, spec.config.caps.agents)
    move_xy = jnp.tile(jnp.asarray([[[0.5, 0.0]]], dtype=jnp.float32), (1, spec.config.caps.agents, 1))
    action = action._replace(move=action.move._replace(move_xy=move_xy))

    step_key = jax.random.PRNGKey(100)
    for tick in range(30):
        if tick == 10:
            killed_alive = state.agents.alive.at[0, 0].set(False).at[0, 8].set(False)
            killed_hp = state.agents.health.at[0, 0].set(0.0).at[0, 8].set(0.0)
            state = state._replace(agents=state.agents._replace(alive=killed_alive, health=killed_hp))

        prev_pos = np.asarray(state.agents.pos[0])
        prev_alive = np.asarray(state.agents.alive[0])
        step_key, subkey = jax.random.split(step_key)
        state, _ = sim_step(subkey, state, action, spec.tables, spec.config, rules=spec.rules)
        next_pos = np.asarray(state.agents.pos[0])
        next_alive = np.asarray(state.agents.alive[0])

        # Invariant 4a: Zero NaN/Inf positions.
        assert np.all(np.isfinite(next_pos))

        # Invariant 3: Zero impossible single-tick teleports (including tick 0 -> tick 1).
        dxy = np.linalg.norm(next_pos[:, :2] - prev_pos[:, :2], axis=-1)
        still_alive = prev_alive & next_alive
        assert np.all(dxy[still_alive] <= 45.0), f"tick {tick}: max dxy={float(np.max(dxy[still_alive]))}"

        # Invariant 4b: Zero movement while dead.
        stay_dead = (~prev_alive) & (~next_alive)
        if np.any(stay_dead):
            dpos_dead = np.linalg.norm(next_pos[stay_dead] - prev_pos[stay_dead], axis=-1)
            assert np.all(dpos_dead == 0.0), f"tick {tick}: dead agent moved by {dpos_dead}"


def test_stage_advance_respawn_uses_distinct_floor_snapped_slots() -> None:
    floor_z = 120.0
    room_a = _area(1, 0.0, 0.0, 512.0, 512.0, z=floor_z)
    room_b = _area(2, 512.0, 0.0, 1024.0, 512.0, z=floor_z)
    areas = (room_a, room_b)
    edges = (
        SimEdge(source=1, target=2, distance=512.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=512.0, seconds=1.0, kind="walk"),
    )
    sees = {a.id: [b.id for b in areas] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    stage0 = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=(256.0, 256.0, floor_z), nav_areas=(1,)),
        attacker_spawn=SimZone(
            name="att0", team=TEAM_SECURITY, spawn_points=((128.0, 256.0, floor_z + 24.0),), nav_areas=(1,)
        ),
        defender_spawn=SimZone(
            name="def0", team=TEAM_INSURGENT, spawn_points=((896.0, 256.0, floor_z + 24.0),), nav_areas=(2,)
        ),
    )
    stage1 = SimStage(
        index=1,
        objective=SimObjective(kind="capture_zone", position=(768.0, 256.0, floor_z), nav_areas=(2,)),
        attacker_spawn=SimZone(
            name="att1",
            team=TEAM_SECURITY,
            spawn_points=(
                (192.0, 192.0, floor_z + 24.0),
                (256.0, 192.0, floor_z + 24.0),
                (320.0, 192.0, floor_z + 24.0),
            ),
            nav_areas=(1,),
        ),
        defender_spawn=SimZone(
            name="def1",
            team=TEAM_INSURGENT,
            spawn_points=(
                (768.0, 192.0, floor_z + 26.0),
                (832.0, 192.0, floor_z + 26.0),
                (896.0, 192.0, floor_z + 26.0),
            ),
            nav_areas=(2,),
        ),
    )
    sim_map = SimMap(
        map_name="respawn_slots_test",
        areas=areas,
        edges=edges,
        visibility=vis,
        stages=(stage0, stage1),
        doors=(),
        attacking_team=TEAM_SECURITY,
    )
    spec = map_spec_from_world(sim_map, weapon_stats_doc=None, num_agents=8, num_rays=0)
    rules = ObjectiveRules(num_stages=2, capture_time=10.0, attacking_team=TEAM_SECURITY)
    state, _ = sim_reset(jax.random.PRNGKey(12), spec.tables, spec.config, batch_size=1, rules=rules)

    # Put attacker 0 in stage-0 capture zone, kill attackers 1..3 and defenders 4..7, trigger stage advance.
    assert spec.tables.objective_zones is not None
    obj0_xyz = spec.tables.objective_zones[0, :3]
    pos = state.agents.pos.at[0, 0].set(obj0_xyz)
    alive = jnp.asarray([[True, False, False, False, False, False, False, False]], dtype=jnp.bool_)
    agents = state.agents._replace(pos=pos, alive=alive)
    obj = state.objectives._replace(capture_progress=jnp.asarray([0.995], dtype=jnp.float32))

    out = step_objectives(agents, obj, jnp.zeros((1,), dtype=jnp.float32), spec.tables, spec.config, rules)
    assert bool(out.stage_captured[0]) is True
    assert bool(jnp.all(out.agents.alive[0])) is True

    respawned_pos = np.asarray(out.agents.pos[0])
    # Respawned attackers (1, 2, 3) and defenders (4, 5, 6, 7) sit on floor_z and do not overlap.
    assert np.all(np.abs(respawned_pos[1:, 2] - floor_z) <= 1e-3)
    assert _min_same_team_xy_dist(respawned_pos[1:4], np.full((3,), TEAM_SECURITY), TEAM_SECURITY) >= MIN_BODY_SEP
    assert _min_same_team_xy_dist(respawned_pos[4:], np.full((4,), TEAM_INSURGENT), TEAM_INSURGENT) >= MIN_BODY_SEP
