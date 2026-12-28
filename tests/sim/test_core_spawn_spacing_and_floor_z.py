"""Unit and rollout invariant tests for spawn spacing and floor-height snapping in sim/core."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_world
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
from mapgen.sim.core.state import (
    MAX_FLOOR_LAYERS,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    snap_pos_to_floor_z,
)
from mapgen.sim.core.step import SimAction, idle_sim_action, sim_reset, sim_step
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix

MIN_BODY_SEP = 2.0 * float(HULL_HALF_WIDTH)
_SHARED_AGENTS = 4
_SHARED_RAYS = 0
_SHARED_BATCH = 2
_FLOOR_Z = -992.0


class _SharedSpecs(NamedTuple):
    multi_spec: MapSpec
    single_spec: MapSpec
    two_stage_spec: MapSpec
    two_stage_rules: ObjectiveRules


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
    floor_z: float = _FLOOR_Z,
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


def _build_two_stage_map(floor_z: float = 120.0) -> SimMap:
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
            spawn_points=((192.0, 192.0, floor_z + 24.0), (256.0, 192.0, floor_z + 24.0)),
            nav_areas=(1,),
        ),
        defender_spawn=SimZone(
            name="def1",
            team=TEAM_INSURGENT,
            spawn_points=((768.0, 192.0, floor_z + 26.0), (832.0, 192.0, floor_z + 26.0)),
            nav_areas=(2,),
        ),
    )
    return SimMap(
        map_name="respawn_slots_test",
        areas=areas,
        edges=edges,
        visibility=vis,
        stages=(stage0, stage1),
        doors=(),
        attacking_team=TEAM_SECURITY,
    )


@pytest.fixture(scope="module")
def shared_specs() -> _SharedSpecs:
    att_pts = tuple((96.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, _FLOOR_Z + 24.0) for i in range(8))
    def_pts = tuple((864.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, _FLOOR_Z + 28.0) for i in range(8))
    multi_spec = map_spec_from_world(
        _build_two_room_map(att_points=att_pts, def_points=def_pts, floor_z=_FLOOR_Z),
        weapon_stats_doc=None,
        num_agents=_SHARED_AGENTS,
        num_rays=_SHARED_RAYS,
    )
    single_spec = map_spec_from_world(
        _build_two_room_map(
            att_points=((256.0, 256.0, _FLOOR_Z + 24.0),),
            def_points=((1024.0, 256.0, _FLOOR_Z + 28.4),),
            floor_z=_FLOOR_Z,
        ),
        weapon_stats_doc=None,
        num_agents=_SHARED_AGENTS,
        num_rays=_SHARED_RAYS,
    )
    two_stage_spec = map_spec_from_world(
        _build_two_stage_map(floor_z=120.0),
        weapon_stats_doc=None,
        num_agents=_SHARED_AGENTS,
        num_rays=_SHARED_RAYS,
    )
    two_stage_rules = ObjectiveRules(num_stages=2, capture_time=10.0, attacking_team=TEAM_SECURITY)
    return _SharedSpecs(
        multi_spec=multi_spec,
        single_spec=single_spec,
        two_stage_spec=two_stage_spec,
        two_stage_rules=two_stage_rules,
    )


def _min_pairwise_xy_dist(pts_xy: np.ndarray) -> float:
    n = int(pts_xy.shape[0])
    assert n >= 2
    min_d = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            min_d = min(min_d, float(np.linalg.norm(pts_xy[i] - pts_xy[j])))
    return min_d


def _min_same_team_xy_dist(pos: np.ndarray, team: np.ndarray, target_team: int) -> float:
    return _min_pairwise_xy_dist(pos[team == target_team, :2])


def _sample_expected_floor_z(hull_grid: np.ndarray, xy: np.ndarray, ref_z: float) -> float:
    ix = int(np.floor(float(xy[0]) / CELL))
    iy = int(np.floor(float(xy[1]) / CELL))
    if hull_grid.ndim == 2:
        return float(hull_grid[ix, iy])
    col = hull_grid[:, ix, iy]
    finite = col[np.isfinite(col)]
    return float(finite[int(np.argmin(np.abs(finite - ref_z)))])


def test_sim_reset_no_same_team_spawn_overlap_with_and_without_spawn_points(shared_specs: _SharedSpecs) -> None:
    # Verify 8-slot per-team map_bridge spacing directly on spawn_points (no extra XLA compile).
    att_pts = tuple((96.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, _FLOOR_Z + 24.0) for i in range(8))
    def_pts = tuple((864.0 + (i % 4) * 64.0, 96.0 + (i // 4) * 64.0, _FLOOR_Z + 28.0) for i in range(8))
    spec_16_multi = map_spec_from_world(
        _build_two_room_map(att_points=att_pts, def_points=def_pts, floor_z=_FLOOR_Z),
        weapon_stats_doc=None,
        num_agents=16,
        num_rays=_SHARED_RAYS,
    )
    assert spec_16_multi.tables.spawn_points is not None
    sp_multi = np.asarray(spec_16_multi.tables.spawn_points[0])
    assert sp_multi.shape == (2, 8, 3)
    assert _min_pairwise_xy_dist(sp_multi[0, :, :2]) >= MIN_BODY_SEP
    assert _min_pairwise_xy_dist(sp_multi[1, :, :2]) >= MIN_BODY_SEP

    spec_16_single = map_spec_from_world(
        _build_two_room_map(
            att_points=((256.0, 256.0, _FLOOR_Z + 24.0),),
            def_points=((1024.0, 256.0, _FLOOR_Z + 28.0),),
            floor_z=_FLOOR_Z,
        ),
        weapon_stats_doc=None,
        num_agents=16,
        num_rays=_SHARED_RAYS,
    )
    assert spec_16_single.tables.spawn_points is not None
    sp_single = np.asarray(spec_16_single.tables.spawn_points[0])
    assert sp_single.shape == (2, 8, 3)
    assert _min_pairwise_xy_dist(sp_single[0, :, :2]) >= MIN_BODY_SEP
    assert _min_pairwise_xy_dist(sp_single[1, :, :2]) >= MIN_BODY_SEP

    # Verify sim_reset with shared static shapes across multi-point, single-point, and legacy tables.
    for seed, spec, drop_points in (
        (1, shared_specs.multi_spec, False),
        (2, shared_specs.single_spec, False),
        (3, shared_specs.single_spec, True),
    ):
        tables = spec.tables._replace(spawn_points=None) if drop_points else spec.tables
        state, _ = sim_reset(jax.random.PRNGKey(seed), tables, spec.config, batch_size=_SHARED_BATCH)
        for b in range(_SHARED_BATCH):
            pos_b = np.asarray(state.agents.pos[b])
            team_b = np.asarray(state.agents.team[b])
            assert _min_same_team_xy_dist(pos_b, team_b, TEAM_SECURITY) >= MIN_BODY_SEP
            assert _min_same_team_xy_dist(pos_b, team_b, TEAM_INSURGENT) >= MIN_BODY_SEP


def test_sim_reset_snaps_floating_spawns_to_floor_z_single_and_multi_storey(shared_specs: _SharedSpecs) -> None:
    # Single-storey: raw spawn points sit 24-28u above floor_z; sim_reset must place agents on floor_z.
    spec = shared_specs.single_spec
    state, _ = sim_reset(jax.random.PRNGKey(7), spec.tables, spec.config, batch_size=_SHARED_BATCH)
    assert spec.tables.hull_grid is not None
    hull_np = np.asarray(spec.tables.hull_grid)
    pos_np = np.asarray(state.agents.pos[0])
    for i in range(pos_np.shape[0]):
        expected_z = _sample_expected_floor_z(hull_np, pos_np[i, :2], _FLOOR_Z)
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

    caps = BucketCaps(areas=64, edges=256, agents=_SHARED_AGENTS, rays=_SHARED_RAYS)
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
    state_ms, _ = sim_reset(jax.random.PRNGKey(9), tables, config, batch_size=_SHARED_BATCH)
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


def test_core_rollout_physics_invariants_over_thirty_ticks(shared_specs: _SharedSpecs) -> None:
    spec = shared_specs.multi_spec
    assert spec.tables.hull_grid is not None
    hull_np = np.asarray(spec.tables.hull_grid)

    state, _ = sim_reset(jax.random.PRNGKey(42), spec.tables, spec.config, batch_size=_SHARED_BATCH, rules=spec.rules)

    # Invariant 1: Zero spawn overlap on both teams at t = 0.
    pos0 = np.asarray(state.agents.pos[0])
    team0 = np.asarray(state.agents.team[0])
    assert _min_same_team_xy_dist(pos0, team0, TEAM_SECURITY) >= MIN_BODY_SEP
    assert _min_same_team_xy_dist(pos0, team0, TEAM_INSURGENT) >= MIN_BODY_SEP

    # Invariant 2: Zero spawn floating at t = 0.
    for i in range(pos0.shape[0]):
        expected_z = _sample_expected_floor_z(hull_np, pos0[i, :2], _FLOOR_Z)
        assert abs(float(pos0[i, 2]) - expected_z) <= 1e-3

    # Run 30 ticks via JIT-compiled lax.scan; mark one agent per team dead after tick 10.
    action = idle_sim_action(_SHARED_BATCH, spec.config.caps.agents)
    move_xy = jnp.tile(jnp.asarray([[[0.5, 0.0]]], dtype=jnp.float32), (_SHARED_BATCH, spec.config.caps.agents, 1))
    action = action._replace(move=action.move._replace(move_xy=move_xy))

    @jax.jit
    def _rollout(
        init_state: SimState,
        keys: jax.Array,
        act: SimAction,
        tables: SimStaticTables,
    ) -> tuple[SimState, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        def _body(
            carry: SimState,
            subkey: jax.Array,
        ) -> tuple[SimState, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
            nxt, _ = sim_step(subkey, carry, act, tables, spec.config, rules=spec.rules)
            return nxt, (carry.agents.pos, carry.agents.alive, nxt.agents.pos, nxt.agents.alive)

        return jax.lax.scan(_body, init_state, keys)

    all_keys = jax.random.split(jax.random.PRNGKey(100), 30)
    state_10, seg1 = _rollout(state, all_keys[:10], action, spec.tables)
    killed_alive = state_10.agents.alive.at[:, 0].set(False).at[:, 2].set(False)
    killed_hp = state_10.agents.health.at[:, 0].set(0.0).at[:, 2].set(0.0)
    state_10 = state_10._replace(agents=state_10.agents._replace(alive=killed_alive, health=killed_hp))
    state_20, seg2 = _rollout(state_10, all_keys[10:20], action, spec.tables)
    _, seg3 = _rollout(state_20, all_keys[20:30], action, spec.tables)

    for seg_offset, (prev_pos_t, prev_alive_t, next_pos_t, next_alive_t) in ((0, seg1), (10, seg2), (20, seg3)):
        prev_pos_np = np.asarray(prev_pos_t)
        prev_alive_np = np.asarray(prev_alive_t)
        next_pos_np = np.asarray(next_pos_t)
        next_alive_np = np.asarray(next_alive_t)
        for step_idx in range(prev_pos_np.shape[0]):
            tick = seg_offset + step_idx
            # Invariant 4a: Zero NaN/Inf positions.
            assert np.all(np.isfinite(next_pos_np[step_idx]))
            # Invariant 3: Zero impossible single-tick teleports (including tick 0 -> tick 1).
            dxy = np.linalg.norm(next_pos_np[step_idx, :, :, :2] - prev_pos_np[step_idx, :, :, :2], axis=-1)
            still_alive = prev_alive_np[step_idx] & next_alive_np[step_idx]
            assert np.all(dxy[still_alive] <= 45.0), f"tick {tick}: max dxy={float(np.max(dxy[still_alive]))}"
            # Invariant 4b: Zero movement while dead.
            stay_dead = (~prev_alive_np[step_idx]) & (~next_alive_np[step_idx])
            if np.any(stay_dead):
                dpos_dead = np.linalg.norm(next_pos_np[step_idx][stay_dead] - prev_pos_np[step_idx][stay_dead], axis=-1)
                assert np.all(dpos_dead == 0.0), f"tick {tick}: dead agent moved by {dpos_dead}"


def test_stage_advance_respawn_uses_distinct_floor_snapped_slots(shared_specs: _SharedSpecs) -> None:
    floor_z = 120.0
    spec = shared_specs.two_stage_spec
    rules = shared_specs.two_stage_rules
    state, _ = sim_reset(jax.random.PRNGKey(12), spec.tables, spec.config, batch_size=_SHARED_BATCH, rules=rules)

    # Put attacker 0 in stage-0 capture zone, kill attacker 1 and defenders 2..3, trigger stage advance.
    assert spec.tables.objective_zones is not None
    obj0_xyz = spec.tables.objective_zones[0, :3]
    pos = state.agents.pos.at[:, 0].set(obj0_xyz[None, :])
    alive = jnp.broadcast_to(jnp.asarray([[True, False, False, False]], dtype=jnp.bool_), (_SHARED_BATCH, 4))
    agents = state.agents._replace(pos=pos, alive=alive)
    obj = state.objectives._replace(capture_progress=jnp.full((_SHARED_BATCH,), 0.995, dtype=jnp.float32))

    out = step_objectives(agents, obj, jnp.zeros((_SHARED_BATCH,), dtype=jnp.float32), spec.tables, spec.config, rules)
    assert bool(jnp.all(out.stage_captured)) is True
    assert bool(jnp.all(out.agents.alive)) is True

    respawned_pos = np.asarray(out.agents.pos[0])
    # Respawned attacker (1) and defenders (2, 3) sit on floor_z and defenders do not overlap.
    assert np.all(np.abs(respawned_pos[1:, 2] - floor_z) <= 1e-3)
    assert _min_pairwise_xy_dist(respawned_pos[2:, :2]) >= MIN_BODY_SEP
