"""Tests for multi-floor hull grid layers and open nav-link floor bridging in core."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.core.explosives import (
    ORD_C4,
    ORD_NONE,
    ExplosivesTables,
    OrdnanceAction,
    default_explosives_tables,
    step_explosives,
)
from mapgen.sim.core.map_bridge import (
    FLOOR_LAYER_MERGE_Z,
    _build_tiled_hull_field,
    _compute_walk_matrices,
    _compute_walk_matrices_jax,
    _extract_hull_grids,
    _extract_hull_grids_with_free,
    _rasterize_areas_grid,
    _resolve_hull_field,
    map_spec_from_simmap,
)
from mapgen.sim.core.movement import (
    _integrate_substeps,
    _sample_grid_floor,
    idle_move_action,
    step_movement,
)
from mapgen.sim.core.state import (
    MAX_FLOOR_LAYERS,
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
from mapgen.sim.core.step import sim_reset
from mapgen.sim.hullfield import (
    CELL,
    HULL_HALF_WIDTH,
    LAYERS,
    STANCE_HEIGHTS,
    HullField,
    field_hits,
    fields_from_hits,
    mesh_triangles,
)
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.regions import write_mesh

_CORE_DIR = Path(__file__).resolve().parents[2] / "src" / "mapgen" / "sim" / "core"


def _rect_area(aid: int, bounds: tuple[float, float, float, float], z: float, place: str) -> SimArea:
    x0, y0, x1, y1 = bounds
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    return SimArea(
        id=aid,
        center=(cx, cy, z),
        attributes=0,
        corners=((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)),
        place=place,
    )


def _has_floor_within(
    grid: np.ndarray, origin_xy: np.ndarray, cell_size: float, xyz: tuple[float, float, float], tol: float
) -> bool:
    ix = int(np.floor((xyz[0] - float(origin_xy[0])) / cell_size))
    iy = int(np.floor((xyz[1] - float(origin_xy[1])) / cell_size))
    assert 0 <= ix < grid.shape[-2]
    assert 0 <= iy < grid.shape[-1]
    col = grid[:, ix, iy]
    finite = np.isfinite(col)
    return bool(np.any(finite & (np.abs(col - np.float32(xyz[2])) < np.float32(tol))))


def _empty_tables(hull_grid: jax.Array, caps: BucketCaps, et: ExplosivesTables | None = None) -> SimStaticTables:
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.zeros((caps.areas, caps.areas), dtype=jnp.int32),
        walk_dist=jnp.zeros((caps.areas, caps.areas), dtype=jnp.float32),
        num_areas=jnp.asarray(1, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        hull_grid=hull_grid,
        explosive_tables=et,
    )


def test_two_storey_building_keeps_bots_on_own_storeys() -> None:
    ground = _rect_area(1, (0.0, 0.0, 400.0, 200.0), 0.0, "ground")
    upper = _rect_area(2, (0.0, 0.0, 400.0, 200.0), 128.0, "upper")
    ground_spawn = (80.0, 100.0, 0.0)
    upper_spawn = (80.0, 100.0, 128.0)
    ground_obj = (320.0, 100.0, 0.0)
    upper_obj = (320.0, 100.0, 128.0)

    sim_map = SimMap(
        map_name="test_two_storey",
        attacking_team=TEAM_SECURITY,
        areas=(ground, upper),
        edges=(),
        visibility=visibility_matrix([1, 2], {1: [1, 2], 2: [1, 2]}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=upper_obj, nav_areas=(2,)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(upper_spawn,), nav_areas=(2,)),
                defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(ground_spawn,), nav_areas=(1,)),
            ),
            SimStage(
                index=1,
                objective=SimObjective(kind="capture_zone", position=ground_obj, nav_areas=(1,)),
                attacker_spawn=SimZone(name="att2", team=TEAM_SECURITY, spawn_points=(ground_spawn,), nav_areas=(1,)),
                defender_spawn=SimZone(name="def2", team=TEAM_INSURGENT, spawn_points=(upper_spawn,), nav_areas=(2,)),
            ),
        ),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0)
    assert spec.tables.hull_grid is not None
    grid = np.asarray(spec.tables.hull_grid)
    assert grid.shape[0] == MAX_FLOOR_LAYERS
    assert grid.dtype == np.float32

    origin = np.asarray(spec.origin_xy)
    for pt in (ground_spawn, upper_spawn, ground_obj, upper_obj):
        assert _has_floor_within(grid, origin, spec.cell_size, pt, tol=40.0)

    state, _ = sim_reset(jax.random.key(1), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    ox, oy = float(origin[0]), float(origin[1])
    agents = state.agents._replace(
        pos=jnp.asarray(
            [
                [
                    [80.0 - ox, 100.0 - oy, 128.0],
                    [80.0 - ox, 100.0 - oy, 0.0],
                ]
            ],
            dtype=jnp.float32,
        ),
        vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        yaw=jnp.zeros((1, 2), dtype=jnp.float32),
        on_ground=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[1, 0]], dtype=jnp.int32),
    )
    walk_east = idle_move_action(1, 2)._replace(
        move_xy=jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (1, 2, 2)),
        want_sprint=jnp.ones((1, 2), dtype=jnp.bool_),
    )
    cur = agents
    for _ in range(40):
        cur = step_movement(cur, walk_east, spec.tables, spec.config)

    # Upstairs bot walks forward staying at z=128; downstairs bot walks underneath staying at z=0.
    assert float(cur.pos[0, 0, 0]) + ox > 180.0
    assert float(cur.pos[0, 0, 2]) == np.float32(128.0)
    assert bool(cur.on_ground[0, 0])
    assert float(cur.pos[0, 1, 0]) + ox > 180.0
    assert float(cur.pos[0, 1, 2]) == np.float32(0.0)
    assert bool(cur.on_ground[0, 1])


def test_extract_hull_grids_preserves_sorted_merged_layers() -> None:
    floors = np.full((6, 6, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((6, 6, LAYERS), dtype=np.float32)
    # Cell (2, 2) has three distinct storeys plus one near-duplicate within FLOOR_LAYER_MERGE_Z.
    floors[2, 2] = np.asarray([256.0, 128.0, 12.0, 0.0], dtype=np.float32)
    free[2, 2] = np.asarray([90.0, 90.0, 90.0, 90.0], dtype=np.float32)
    # Cell (3, 3) has four distinct storeys.
    floors[3, 3] = np.asarray([0.0, 100.0, 200.0, 300.0], dtype=np.float32)
    free[3, 3] = np.asarray([80.0, 80.0, 80.0, 80.0], dtype=np.float32)
    # Cell (4, 4) has a low-clearance layer that cannot even be crouched under.
    floors[4, 4] = np.asarray([0.0, 128.0, -np.inf, -np.inf], dtype=np.float32)
    free[4, 4] = np.asarray([10.0, 90.0, 0.0, 0.0], dtype=np.float32)

    hull = HullField(
        origin=np.asarray([16.0, 32.0], dtype=np.float32),
        floors=floors,
        free=free,
        sight=None,
    )
    walk_stand, walk_crouch, grid, origin = _extract_hull_grids(hull, cell_size=CELL)
    assert grid.shape == (MAX_FLOOR_LAYERS, 6, 6)
    assert np.allclose(origin, [16.0, 32.0])
    assert bool(walk_stand[2, 2])
    assert bool(walk_crouch[2, 2])
    assert np.allclose(grid[:3, 2, 2], [0.0, 128.0, 256.0])
    assert np.isnan(grid[3, 2, 2])
    assert FLOOR_LAYER_MERGE_Z > 12.0
    assert np.allclose(grid[:, 3, 3], [0.0, 100.0, 200.0, 300.0])
    assert np.isclose(grid[0, 4, 4], 128.0)
    assert bool(np.all(np.isnan(grid[1:, 4, 4])))
    assert bool(np.all(np.isnan(grid[:, 0, 0])))


def test_sixty_unit_gap_bridged_along_open_link_and_blocked_stays_open() -> None:
    area_a = _rect_area(1, (0.0, 0.0, 120.0, 120.0), 0.0, "a")
    area_b = _rect_area(2, (180.0, 0.0, 300.0, 120.0), 0.0, "b")
    area_c = _rect_area(3, (360.0, 0.0, 480.0, 120.0), 0.0, "c")

    sim_map = SimMap(
        map_name="test_gap_bridge",
        attacking_team=TEAM_SECURITY,
        areas=(area_a, area_b, area_c),
        edges=(
            SimEdge(source=1, target=2, distance=180.0, seconds=1.0, kind="walk"),
            SimEdge(source=2, target=1, distance=180.0, seconds=1.0, kind="walk"),
            SimEdge(source=2, target=3, distance=180.0, seconds=1.0, kind="walk"),
        ),
        blocked_links=frozenset({(2, 3)}),
        visibility=visibility_matrix([1, 2, 3], {1: [1, 2, 3], 2: [1, 2, 3], 3: [1, 2, 3]}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=area_b.center, nav_areas=(2,)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(area_a.center,), nav_areas=(1,)),
                defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(area_b.center,), nav_areas=(2,)),
            ),
        ),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0)
    assert spec.tables.hull_grid is not None
    grid = np.asarray(spec.tables.hull_grid)
    ox, oy = float(spec.origin_xy[0]), float(spec.origin_xy[1])

    # Blocked link gap between area_b (x=300) and area_c (x=360) must remain unbridged at x=330.
    mid_blocked_ix = int(np.floor((330.0 - ox) / spec.cell_size))
    mid_y_iy = int(np.floor((60.0 - oy) / spec.cell_size))
    assert bool(np.all(np.isnan(grid[:, mid_blocked_ix, mid_y_iy])))

    # Walk directly across the 60u open gap from area_a center (60, 60) to area_b center (240, 60)
    # via _integrate_substeps.
    pos = jnp.asarray([[[60.0 - ox, 60.0 - oy, 0.0]]], dtype=jnp.float32)
    vel_xy = jnp.asarray([[[220.0, 0.0]]], dtype=jnp.float32)
    vz = jnp.zeros((1, 1), dtype=jnp.float32)
    on_ground = jnp.ones((1, 1), dtype=jnp.bool_)
    airborne = jnp.zeros((1, 1), dtype=jnp.bool_)
    fall_start = jnp.full((1, 1), jnp.nan, dtype=jnp.float32)
    live = jnp.ones((1, 1), dtype=jnp.bool_)
    origin_zero = jnp.zeros((1, 2), dtype=jnp.float32)
    dir_east = jnp.asarray([[[1.0, 0.0]]], dtype=jnp.float32)

    for _ in range(30):
        pos, vel_xy, vz, on_ground, airborne, fall_start, _ = _integrate_substeps(
            pos,
            vel_xy,
            vz,
            on_ground,
            airborne,
            fall_start_z=fall_start,
            dir_scaled=dir_east,
            wish_speed=jnp.full((1, 1), 220.0, dtype=jnp.float32),
            speed_cap=jnp.full((1, 1), 220.0, dtype=jnp.float32),
            ladder_climb_speed=jnp.zeros((1, 1), dtype=jnp.float32),
            on_ladder=jnp.zeros((1, 1), dtype=jnp.bool_),
            live=live,
            tables=spec.tables,
            origin=origin_zero,
            cell_size=spec.cell_size,
            body_radius=HULL_HALF_WIDTH,
            substeps=2,
            h=0.025,
            init_on_ground=on_ground,
            init_airborne_jump=airborne,
        )

    assert float(pos[0, 0, 0]) + ox >= 235.0
    assert np.isfinite(float(pos[0, 0, 2]))
    assert bool(on_ground[0, 0])


def test_diagonal_and_sloped_open_link_bridge() -> None:
    area_a = _rect_area(1, (0.0, 0.0, 80.0, 80.0), 0.0, "low")
    area_b = _rect_area(2, (140.0, 140.0, 220.0, 220.0), 32.0, "high")
    edges = (SimEdge(source=1, target=2, distance=180.0, seconds=1.0, kind="walk"),)
    _, _, grid, origin = _rasterize_areas_grid((area_a, area_b), CELL, edges=edges)
    # Check midpoint of the diagonal gap (110, 110) has floor near interpolated z=16.
    assert _has_floor_within(grid, origin, CELL, (110.0, 110.0, 16.0), tol=8.0)

    # Walk diagonally along the bridge with footprint corners checked.
    ox, oy = float(origin[0]), float(origin[1])
    pts_xy = jnp.asarray([[[110.0 - ox, 110.0 - oy]]], dtype=jnp.float32)
    cur_z = jnp.asarray([[16.0]], dtype=jnp.float32)
    ok, support_z = _sample_grid_floor(
        jnp.asarray(grid),
        pts_xy,
        cur_z,
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=CELL,
        body_radius=HULL_HALF_WIDTH,
    )
    assert bool(ok[0, 0])
    assert abs(float(support_z[0, 0]) - 16.0) < 12.0


def test_backward_compat_2d_and_arbitrary_layer_count_and_overhang() -> None:
    origin = jnp.zeros((1, 2), dtype=jnp.float32)
    # 2D grid still works identically.
    grid_2d = jnp.full((32, 32), 5.0, dtype=jnp.float32)
    ok_2d, z_2d = _sample_grid_floor(
        grid_2d,
        jnp.asarray([[[64.0, 64.0]]], dtype=jnp.float32),
        jnp.asarray([[5.0]], dtype=jnp.float32),
        origin_xy=origin,
        cell_size=CELL,
        body_radius=HULL_HALF_WIDTH,
    )
    assert bool(ok_2d[0, 0])
    assert float(z_2d[0, 0]) == 5.0

    # Non-default layer count (L=2) and overhang behavior.
    grid_l2 = jnp.full((2, 32, 32), jnp.nan, dtype=jnp.float32)
    grid_l2 = grid_l2.at[0].set(0.0).at[1, :16, :].set(128.0)

    # Airborne agent at z=110 directly below upper floor (z=128) selects 0.0, not 128.0.
    caps = BucketCaps(areas=4, edges=4, agents=2)
    tables = _empty_tables(grid_l2, caps)
    config = SimConfig(dt=0.05, max_move_substeps=2, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(3), 1, caps)
    agents = state.agents._replace(
        pos=jnp.asarray([[[64.0, 64.0, 110.0], [120.0, 64.0, 128.0]]], dtype=jnp.float32),
        vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        on_ground=jnp.asarray([[False, True]], dtype=jnp.bool_),
    )
    # Agent 0 falls toward 0.0; agent 1 walks east off the balcony at x=128 and drops.
    act = idle_move_action(1, 2)._replace(
        move_xy=jnp.asarray([[[0.0, 0.0], [1.0, 0.0]]], dtype=jnp.float32),
        want_sprint=jnp.asarray([[False, True]], dtype=jnp.bool_),
    )
    cur = agents
    for _ in range(20):
        cur = step_movement(cur, act, tables, config)
    assert float(cur.pos[0, 0, 2]) < 110.0
    assert float(cur.pos[0, 1, 2]) < 128.0


def test_explosives_and_batched_4d_multifloor_grid() -> None:
    caps = BucketCaps(agents=2, ordnance=4, smoke=2, fire=2)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps)
    et = default_explosives_tables()._replace(floor_z=jnp.asarray(-500.0, dtype=jnp.float32))
    grid = jnp.full((MAX_FLOOR_LAYERS, 32, 32), jnp.nan, dtype=jnp.float32).at[0].set(0.0).at[1].set(128.0)
    tables = _empty_tables(grid, caps, et=et)
    state = init_empty_state(jax.random.PRNGKey(7), 1, caps)
    world = state.world._replace(
        ordnance_active=jnp.asarray([[True, True, False, False]], dtype=jnp.bool_),
        ordnance_pos=jnp.asarray(
            [[[64.0, 64.0, 130.0], [64.0, 64.0, 10.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            dtype=jnp.float32,
        ),
        ordnance_vel=jnp.asarray(
            [[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            dtype=jnp.float32,
        ),
        ordnance_kind=jnp.asarray([[ORD_C4, ORD_C4, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        ordnance_owner=jnp.zeros((1, 4), dtype=jnp.int32),
    )
    zero_act = OrdnanceAction(
        throw_kind=jnp.zeros((1, 2), dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 2), dtype=jnp.bool_),
    )
    out = step_explosives(jax.random.PRNGKey(8), state.agents, state.perception, world, zero_act, tables, config)
    assert np.isclose(float(out.world.ordnance_pos[0, 0, 2]), 128.0, atol=1e-3)
    assert np.isclose(float(out.world.ordnance_pos[0, 1, 2]), 0.0, atol=1e-3)

    # 4D batched [B, L, W, H] grid works in both explosives and movement.
    grid_4d = jnp.stack(
        [
            jnp.full((2, 32, 32), jnp.nan, dtype=jnp.float32).at[0].set(0.0).at[1].set(128.0),
            jnp.full((2, 32, 32), jnp.nan, dtype=jnp.float32).at[0].set(10.0).at[1].set(200.0),
        ],
        axis=0,
    )
    state2 = init_empty_state(jax.random.PRNGKey(9), 2, caps)
    tables_4d = _empty_tables(grid_4d, caps, et=et)
    world2 = state2.world._replace(
        ordnance_active=jnp.zeros((2, 4), dtype=jnp.bool_).at[:, 0].set(True),
        ordnance_pos=jnp.zeros((2, 4, 3), dtype=jnp.float32)
        .at[0, 0]
        .set(jnp.asarray([64.0, 64.0, 130.0]))
        .at[1, 0]
        .set(jnp.asarray([64.0, 64.0, 202.0])),
        ordnance_vel=jnp.zeros((2, 4, 3), dtype=jnp.float32).at[:, 0].set(jnp.asarray([0.0, 0.0, -200.0])),
        ordnance_kind=jnp.zeros((2, 4), dtype=jnp.int8).at[:, 0].set(ORD_C4),
        ordnance_owner=jnp.zeros((2, 4), dtype=jnp.int32),
    )
    zero_act2 = OrdnanceAction(
        throw_kind=jnp.zeros((2, 2), dtype=jnp.int8),
        throw_vel=jnp.zeros((2, 2, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((2, 2), dtype=jnp.bool_),
    )
    out4d = step_explosives(
        jax.random.PRNGKey(10), state2.agents, state2.perception, world2, zero_act2, tables_4d, config
    )
    assert np.isclose(float(out4d.world.ordnance_pos[0, 0, 2]), 128.0, atol=1e-3)
    assert np.isclose(float(out4d.world.ordnance_pos[1, 0, 2]), 200.0, atol=1e-3)

    ok4, z4 = _sample_grid_floor(
        grid_4d,
        jnp.asarray([[[64.0, 64.0], [64.0, 64.0]], [[64.0, 64.0], [64.0, 64.0]]], dtype=jnp.float32),
        jnp.asarray([[0.0, 128.0], [10.0, 200.0]], dtype=jnp.float32),
        origin_xy=jnp.zeros((2, 2), dtype=jnp.float32),
        cell_size=CELL,
        body_radius=HULL_HALF_WIDTH,
    )
    assert bool(jnp.all(ok4))
    assert np.allclose(np.asarray(z4), [[0.0, 128.0], [10.0, 200.0]])


def test_multifloor_jit_parity_and_core_invariants() -> None:
    caps = BucketCaps(areas=4, edges=4, agents=2)
    config = SimConfig(dt=0.05, max_move_substeps=2, caps=caps)
    grid = jnp.full((MAX_FLOOR_LAYERS, 32, 32), jnp.nan, dtype=jnp.float32).at[0].set(0.0).at[1].set(128.0)
    tables = _empty_tables(grid, caps)
    state = init_empty_state(jax.random.PRNGKey(12), 2, caps)
    agents = state.agents._replace(
        pos=jnp.asarray(
            [
                [[64.0, 64.0, 128.0], [64.0, 64.0, 0.0]],
                [[80.0, 80.0, 0.0], [80.0, 80.0, 128.0]],
            ],
            dtype=jnp.float32,
        ),
        alive=jnp.ones((2, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 2), dtype=jnp.bool_),
        on_ground=jnp.ones((2, 2), dtype=jnp.bool_),
    )
    act = idle_move_action(2, 2)._replace(
        move_xy=jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (2, 2, 2)),
    )

    jaxpr_text = str(jax.make_jaxpr(lambda a, m: step_movement(a, m, tables, config))(agents, act))
    assert "while" not in jaxpr_text
    assert "cond" not in jaxpr_text
    assert "pure_callback" not in jaxpr_text
    assert "io_callback" not in jaxpr_text
    assert "float64" not in jaxpr_text

    with jax.disable_jit():
        eager = step_movement(agents, act, tables, config)
    compiled = jax.jit(lambda a, m: step_movement(a, m, tables, config))(agents, act)

    for leaf_j, leaf_e in zip(jax.tree_util.tree_leaves(compiled), jax.tree_util.tree_leaves(eager), strict=True):
        if jnp.issubdtype(leaf_j.dtype, jnp.floating):
            assert leaf_j.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(leaf_j), np.asarray(leaf_e), rtol=1e-5, atol=1e-5, equal_nan=True)

    # Confirm touched core modules contain no nested jax.jit and no legacy env imports.
    legacy = (
        "jaxbatch",
        "level0env",
        "level1env",
        "level2env",
        "level0hook",
        "jaxstock",
        "jaxmotor",
        "jaxexplosives",
        "level1loop",
    )
    for name in ("state.py", "movement.py", "explosives.py", "map_bridge.py"):
        src = (_CORE_DIR / name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in legacy:
                    assert bad not in node.module
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in legacy:
                        assert bad not in alias.name
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                        assert inner.func.attr != "jit"


def test_extract_hull_grids_with_free_preserves_matching_clearance() -> None:
    """_extract_hull_grids_with_free keeps per-layer free clearance aligned with sorted floors."""
    floors = np.full((4, 4, 3), -np.inf, dtype=np.float32)
    free = np.zeros((4, 4, 3), dtype=np.float32)
    floors[2, 2] = np.asarray([144.0, 0.0, 4.0], dtype=np.float32)
    free[2, 2] = np.asarray([200.0, 110.0, 120.0], dtype=np.float32)

    hull = HullField(origin=np.zeros((2,), dtype=np.float32), floors=floors, free=free, sight=None)
    _, _, floor_grid, free_grid, _ = _extract_hull_grids_with_free(hull, cell_size=CELL)
    assert np.allclose(floor_grid[:2, 2, 2], [0.0, 144.0])
    assert np.allclose(free_grid[:2, 2, 2], [120.0, 200.0])
    assert bool(np.all(np.isnan(free_grid[2:, 2, 2])))


def test_upper_floor_wall_over_doorway_blocks_upper_bot_allows_lower_bot_and_open_ledge() -> None:
    """Upper-floor bot stops at a solid wall over a lower doorway; lower bot passes; open ledge falls."""
    cell = 16.0
    nx, ny = 12, 16
    floor_grid = np.full((2, nx, ny), np.float32(np.nan), dtype=np.float32)
    free_grid = np.full((2, nx, ny), np.float32(np.nan), dtype=np.float32)

    # Lower storey at z=0 with ceiling at z=120 everywhere by default.
    floor_grid[0, :, :] = 0.0
    free_grid[0, :, :] = 120.0

    # Upper storey floor at z=144 exists for y_idx >= 8 (y >= 128).
    floor_grid[1, :, 8:] = 144.0
    free_grid[1, :, 8:] = 200.0

    # For x_idx in [6..10], y_idx < 8 is an open courtyard/ledge (clear sky above lower floor).
    # For x_idx in [0..5], y_idx < 8 has a lower doorway (floor=0, free=120 -> solid wall above z=120).
    free_grid[0, 6:11, :8] = 400.0

    tables = SimStaticTables(
        area_centers=jnp.zeros((1, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((1, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((1, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((1,), dtype=jnp.int32),
        edge_dst=jnp.zeros((1,), dtype=jnp.int32),
        edge_flags=jnp.zeros((1,), dtype=jnp.int16),
        walk_next=jnp.zeros((1, 1), dtype=jnp.int32),
        walk_dist=jnp.zeros((1, 1), dtype=jnp.float32),
        num_areas=jnp.asarray(1, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        hull_grid=jnp.asarray(floor_grid, dtype=jnp.float32),
        hull_free=jnp.asarray(free_grid, dtype=jnp.float32),
    )
    origin_zero = jnp.zeros((1, 2), dtype=jnp.float32)
    dir_south = jnp.asarray([[[0.0, -1.0]]], dtype=jnp.float32)
    live = jnp.ones((1, 1), dtype=jnp.bool_)

    def _walk_south(start_xyz: tuple[float, float, float], ticks: int = 25) -> tuple[float, float]:
        pos = jnp.asarray([[list(start_xyz)]], dtype=jnp.float32)
        vel_xy = jnp.zeros((1, 1, 2), dtype=jnp.float32)
        vz = jnp.zeros((1, 1), dtype=jnp.float32)
        on_ground = jnp.ones((1, 1), dtype=jnp.bool_)
        airborne = jnp.zeros((1, 1), dtype=jnp.bool_)
        fall_start = jnp.full((1, 1), jnp.nan, dtype=jnp.float32)
        for _ in range(ticks):
            pos, vel_xy, vz, on_ground, airborne, fall_start, _ = _integrate_substeps(
                pos,
                vel_xy,
                vz,
                on_ground,
                airborne,
                fall_start_z=fall_start,
                dir_scaled=dir_south,
                wish_speed=jnp.full((1, 1), 180.0, dtype=jnp.float32),
                speed_cap=jnp.full((1, 1), 180.0, dtype=jnp.float32),
                ladder_climb_speed=jnp.zeros((1, 1), dtype=jnp.float32),
                on_ladder=jnp.zeros((1, 1), dtype=jnp.bool_),
                live=live,
                tables=tables,
                origin=origin_zero,
                cell_size=cell,
                body_radius=HULL_HALF_WIDTH,
                substeps=2,
                h=0.05,
                init_on_ground=on_ground,
                init_airborne_jump=airborne,
            )
        return float(pos[0, 0, 1]), float(pos[0, 0, 2])

    # 1. Upper-floor bot at (x=48, y=160, z=144) walking south toward wall over doorway (y_idx=7, center=120)
    #    stops before its footprint reaches cell 7's center (y >= 120 + 17 = 137).
    y_upper, z_upper = _walk_south((48.0, 160.0, 144.0))
    assert y_upper >= 137.0, f"Upper-floor bot clipped through wall over doorway to y={y_upper:.1f}"
    assert abs(z_upper - 144.0) < 1.0

    # 2. Lower-floor bot at (x=48, y=160, z=0) walking south through doorway passes y < 100.
    y_lower, z_lower = _walk_south((48.0, 160.0, 0.0))
    assert y_lower < 100.0, f"Lower-floor bot failed to walk through doorway: y={y_lower:.1f}"
    assert abs(z_lower - 0.0) < 1.0

    # 3. Upper-floor bot at (x=128, y=160, z=144) walking south off open ledge crosses ledge and falls to z=0.
    y_ledge, z_ledge = _walk_south((128.0, 160.0, 144.0), ticks=35)
    assert y_ledge < 100.0, f"Upper-floor bot blocked by open ledge: y={y_ledge:.1f}"
    assert abs(z_ledge - 0.0) < 2.0, f"Upper-floor bot did not fall to lower floor: z={z_ledge:.1f}"


def _box_collision_mesh(boxes: list[tuple[float, float, float, float, float, float]]) -> CollisionMesh:
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    quad_tris = np.asarray(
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
    for x0, y0, z0, x1, y1, z1 in boxes:
        base = len(verts_list) * 8
        corners = np.asarray(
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
        verts_list.append(corners)
        faces_list.append(quad_tris + base)
    verts = np.concatenate(verts_list, axis=0)
    faces = np.concatenate(faces_list, axis=0)
    return CollisionMesh(vertices=verts, faces=faces)


def test_tiled_hull_field_matches_untiled_field() -> None:
    """Tiled HullField rasterization matches a single-pass build bit-for-bit."""
    mesh = _box_collision_mesh(
        [
            (0.0, 0.0, -16.0, 200.0, 200.0, 0.0),
            (40.0, 40.0, 128.0, 160.0, 160.0, 144.0),
            (96.0, 0.0, 0.0, 112.0, 200.0, 96.0),
        ]
    )
    box = np.asarray([0.0, 0.0, 200.0, 200.0], dtype=np.float64)
    z_span = (-64.0, 256.0)
    untiled = fields_from_hits([field_hits(mesh_triangles(mesh), box, z_span, CELL)])[0]
    tiled = _build_tiled_hull_field(mesh, box, z_span, cell=CELL, tile_cells=8)
    np.testing.assert_array_equal(tiled.origin, untiled.origin)
    np.testing.assert_array_equal(tiled.floors, untiled.floors)
    np.testing.assert_array_equal(tiled.free, untiled.free)
    assert tiled.sight is None


def test_simmesh_thin_wall_stops_bot_and_preserves_open_sky_clearance(tmp_path: Path) -> None:
    """A thin 12-unit wall between adjacent nav areas stops movement and open sky keeps real free height."""
    # Floor at z=0 from x=-200..200, y=-100..100, split by a 12-unit-thick wall at x=[-12, 0], z=[0, 128].
    # Nav areas sit right up against both sides of the wall (modeled on a spawn-yard perimeter wall).
    mesh = _box_collision_mesh(
        [
            (-200.0, -100.0, -16.0, 200.0, 100.0, 0.0),
            (-12.0, -100.0, 0.0, 0.0, 100.0, 128.0),
        ]
    )
    map_name = "thin_wall_yard"
    write_mesh(tmp_path / f"{map_name}.simmesh.npz", mesh)

    east_area = _rect_area(1, (8.0, -64.0, 128.0, 64.0), 0.0, "yard_east")
    west_area = _rect_area(2, (-128.0, -64.0, -20.0, 64.0), 0.0, "yard_west")
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=(64.0, 0.0, 0.0), nav_areas=(1,)),
        attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((64.0, 0.0, 0.0),), nav_areas=(1,)),
        defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=((-64.0, 0.0, 0.0),), nav_areas=(2,)),
    )
    sim_map = SimMap(
        map_name=map_name,
        attacking_team=TEAM_SECURITY,
        areas=(east_area, west_area),
        edges=(SimEdge(source=1, target=2, distance=128.0, seconds=1.0, kind="walk"),),
        visibility=visibility_matrix([1, 2], {1: [1], 2: [2]}),
        stages=(stage,),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=4, sim_cache=tmp_path)
    assert spec.tables.hull_free is not None

    # Open-sky cells inside both nav areas keep large real clearance (never a low placeholder like 103.0).
    origin = np.asarray(spec.origin_xy, dtype=np.float32)
    ix_east = int(np.floor((64.0 - float(origin[0])) / CELL))
    iy_mid = int(np.floor((0.0 - float(origin[1])) / CELL))
    free_east = np.asarray(spec.tables.hull_free[:, ix_east, iy_mid], dtype=np.float32)
    finite_free = free_east[np.isfinite(free_east)]
    assert finite_free.size >= 1
    assert float(np.max(finite_free)) >= 1000.0

    # A bot walking straight west from x=48 toward x=-64 must stop east of the wall (x > 0).
    state, _ = sim_reset(jax.random.PRNGKey(0), spec.tables, spec.config, batch_size=1)
    start_local = jnp.asarray([48.0 - float(origin[0]), 0.0 - float(origin[1]), 0.0], dtype=jnp.float32)
    agents = state.agents._replace(
        pos=state.agents.pos.at[0, 0].set(start_local),
        vel=jnp.zeros_like(state.agents.vel),
        alive=state.agents.alive.at[0, 0].set(True),
        on_ground=state.agents.on_ground.at[0, 0].set(True),
        stance=state.agents.stance.at[0, 0].set(0),
        yaw=state.agents.yaw.at[0, 0].set(jnp.float32(180.0)),
    )
    act = idle_move_action(1, spec.config.caps.agents)
    act = act._replace(move_xy=act.move_xy.at[0, 0].set(jnp.asarray([-1.0, 0.0], dtype=jnp.float32)))
    for _ in range(40):
        agents = step_movement(agents, act, spec.tables, spec.config, world=state.world)
    end_x = float(agents.pos[0, 0, 0]) + float(origin[0])
    assert end_x > 0.0, f"Bot walked through 12-unit wall: end_x={end_x:.2f}"

    # _resolve_hull_field remains compatible with pre-resolved HullField callers and matches direct build.
    resolved = _resolve_hull_field(sim_map, None, tmp_path)
    assert isinstance(resolved, HullField)
    spec_pre = map_spec_from_simmap(replace(sim_map, hull_field=resolved), num_agents=2, num_rays=0, sim_cache=tmp_path)
    np.testing.assert_array_equal(np.asarray(spec_pre.origin_xy), origin)
    np.testing.assert_array_equal(np.asarray(spec_pre.tables.hull_grid), np.asarray(spec.tables.hull_grid))
    assert spec_pre.tables.hull_free is not None
    np.testing.assert_array_equal(np.asarray(spec_pre.tables.hull_free), np.asarray(spec.tables.hull_free))


def test_exact_hull_footprint_passes_narrow_corridor_without_wall_stamping() -> None:
    """Exact HullField footprint fits a 34-unit hull in a 4-cell open corridor while blocking walls."""
    cell = CELL
    nx, ny = 24, 24
    floor_grid = np.full((MAX_FLOOR_LAYERS, nx, ny), np.float32(np.nan), dtype=np.float32)
    free_grid = np.full((MAX_FLOOR_LAYERS, nx, ny), np.float32(np.nan), dtype=np.float32)

    # Open corridor on y cells 8..11 (centers 68, 76, 84, 92 -> 32u span inside 40u clearance).
    # Solid wall at y <= 7 (center <= 60) and low overhang at y >= 12 (free=55 < 75 standing height).
    floor_grid[0, :, 8:12] = 0.0
    free_grid[0, :, 8:12] = 10000.0
    floor_grid[0, :, 12:] = 0.0
    free_grid[0, :, 12:] = 55.0

    # Center y=80: (80 - 17, 80 + 17] = (63, 97] contains only centers {68, 76, 84, 92} -> all open.
    ok_corridor, _ = _sample_grid_floor(
        jnp.asarray(floor_grid),
        jnp.asarray([[[96.0, 80.0]]], dtype=jnp.float32),
        jnp.asarray([[0.0]], dtype=jnp.float32),
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=cell,
        body_radius=HULL_HALF_WIDTH,
        hull_free=jnp.asarray(free_grid),
    )
    assert bool(ok_corridor[0, 0])

    # Shifting south to y=76 reaches center 60 (wall) -> blocked.
    ok_wall, _ = _sample_grid_floor(
        jnp.asarray(floor_grid),
        jnp.asarray([[[96.0, 76.0]]], dtype=jnp.float32),
        jnp.asarray([[0.0]], dtype=jnp.float32),
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=cell,
        body_radius=HULL_HALF_WIDTH,
        hull_free=jnp.asarray(free_grid),
    )
    assert not bool(ok_wall[0, 0])

    # Shifting north to y=84 reaches center 100 (low overhang free=55 < 75) -> blocked.
    ok_overhang, _ = _sample_grid_floor(
        jnp.asarray(floor_grid),
        jnp.asarray([[[96.0, 84.0]]], dtype=jnp.float32),
        jnp.asarray([[0.0]], dtype=jnp.float32),
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=cell,
        body_radius=HULL_HALF_WIDTH,
        hull_free=jnp.asarray(free_grid),
    )
    assert not bool(ok_overhang[0, 0])


def test_compute_walk_matrices_jax_matches_dense_numpy() -> None:
    """Sparse JAX walk-matrix scatter matches dense NumPy output for large-map target routing."""
    edge_src = np.asarray([0, 0, 1, 2, 3, 1], dtype=np.int32)
    edge_dst = np.asarray([1, 1, 2, 3, 4, 3], dtype=np.int32)
    edge_dist = np.asarray([10.0, 4.0, 5.0, 6.0, 3.0, 20.0], dtype=np.float32)

    wn_np, wd_np = _compute_walk_matrices(
        5,
        edge_src,
        edge_dst,
        edge_dist,
        8,
        max_all_pairs_areas=2,
        target_indices=[3, 4],
    )
    wn_j, wd_j = _compute_walk_matrices_jax(
        5,
        edge_src,
        edge_dst,
        edge_dist,
        8,
        max_all_pairs_areas=2,
        target_indices=[3, 4],
    )
    np.testing.assert_array_equal(np.asarray(wn_j), wn_np)
    np.testing.assert_allclose(np.asarray(wd_j), wd_np, rtol=0.0, atol=0.0)


def test_crouched_bot_under_low_overhang_cannot_stand_and_stays_mobile() -> None:
    """Crouched bot under a 56u overhang stays crouched when requesting stand, walks out, then stands."""
    cell = 16.0
    nx, ny = 24, 12
    floor_z = -66.7
    overhang_free = 55.7
    floor_grid = np.full((1, nx, ny), np.float32(floor_z), dtype=np.float32)
    free_grid = np.full((1, nx, ny), np.float32(200.0), dtype=np.float32)
    # Low overhang across x_idx < 12 (x < 192): enough for crouch (49u), too low for stand (75u).
    free_grid[0, :12, :] = np.float32(overhang_free)

    caps = BucketCaps(areas=1, edges=1, agents=1)
    tables = _empty_tables(jnp.asarray(floor_grid, dtype=jnp.float32), caps)._replace(
        hull_free=jnp.asarray(free_grid, dtype=jnp.float32),
    )
    config = SimConfig(dt=0.05, max_move_substeps=2, caps=caps, enable_prone=True)
    state = init_empty_state(jax.random.PRNGKey(21), 1, caps)
    agents = state.agents._replace(
        pos=jnp.asarray([[[96.0, 96.0, floor_z]]], dtype=jnp.float32),
        vel=jnp.zeros((1, 1, 3), dtype=jnp.float32),
        yaw=jnp.zeros((1, 1), dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8),
        alive=jnp.ones((1, 1), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 1), dtype=jnp.bool_),
        on_ground=jnp.ones((1, 1), dtype=jnp.bool_),
        motor=state.agents.motor._replace(crouch_frac=jnp.ones((1, 1), dtype=jnp.float32)),
    )

    # Request stand + walk east while under the 55.7u overhang.
    walk_stand = idle_move_action(1, 1)._replace(
        move_xy=jnp.asarray([[[1.0, 0.0]]], dtype=jnp.float32),
        want_stance=jnp.asarray([[STANCE_STAND]], dtype=jnp.int8),
    )
    cur = agents
    for _ in range(10):
        cur = step_movement(cur, walk_stand, tables, config, cell_size=cell)
        # While still under the overhang (footprint x + body_radius < 192), bot must stay crouched.
        if float(cur.pos[0, 0, 0]) + HULL_HALF_WIDTH < 192.0:
            assert int(cur.stance[0, 0]) == STANCE_CROUCH

    # Bot remained mobile under the overhang and moved east.
    assert float(cur.pos[0, 0, 0]) > 130.0
    assert abs(float(cur.pos[0, 0, 2]) - floor_z) < 1e-2

    # Keep walking east past x=192 + body_radius into open 200u clearance; bot should stand up.
    for _ in range(30):
        cur = step_movement(cur, walk_stand, tables, config, cell_size=cell)
    assert float(cur.pos[0, 0, 0]) > 220.0
    assert int(cur.stance[0, 0]) == STANCE_STAND

    # Prone bot under the same 55.7u overhang requesting stand rises to crouch (49u)
    # instead of staying prone (24u); requesting crouch also rises to crouch.
    prone_agents = agents._replace(
        stance=jnp.asarray([[STANCE_PRONE]], dtype=jnp.int8),
        motor=agents.motor._replace(prone_cooldown=jnp.zeros((1, 1), dtype=jnp.float32)),
    )
    try_stand = idle_move_action(1, 1)._replace(want_stance=jnp.asarray([[STANCE_STAND]], dtype=jnp.int8))
    after_stand = step_movement(prone_agents, try_stand, tables, config, cell_size=cell)
    assert int(after_stand.stance[0, 0]) == STANCE_CROUCH

    try_crouch = idle_move_action(1, 1)._replace(want_stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8))
    after_crouch = step_movement(prone_agents, try_crouch, tables, config, cell_size=cell)
    assert int(after_crouch.stance[0, 0]) == STANCE_CROUCH

    # Prone bot under a 35u overhang (too low for crouch at 49u) stays prone when requesting stand.
    very_low_free = np.full((1, nx, ny), np.float32(35.0), dtype=np.float32)
    tables_very_low = tables._replace(hull_free=jnp.asarray(very_low_free, dtype=jnp.float32))
    after_very_low = step_movement(prone_agents, try_stand, tables_very_low, config, cell_size=cell)
    assert int(after_very_low.stance[0, 0]) == STANCE_PRONE


def test_jump_under_low_ceiling_clamps_head_and_lands_cleanly() -> None:
    """Jumping under an 80u or 56u ceiling bonks head at ceiling - body_height, zeroes vz, and lands."""
    cell = 16.0
    nx, ny = 12, 12

    # Case 1: Standing bot (75u) jumping under an 80u ceiling (max z = 5.0).
    floor_grid = np.zeros((1, nx, ny), dtype=np.float32)
    free_grid = np.full((1, nx, ny), np.float32(80.0), dtype=np.float32)
    caps = BucketCaps(areas=1, edges=1, agents=1)
    tables = _empty_tables(jnp.asarray(floor_grid, dtype=jnp.float32), caps)._replace(
        hull_free=jnp.asarray(free_grid, dtype=jnp.float32),
    )
    config = SimConfig(dt=0.05, max_move_substeps=2, caps=caps, enable_jump=True)
    state = init_empty_state(jax.random.PRNGKey(22), 1, caps)
    agents = state.agents._replace(
        pos=jnp.asarray([[[96.0, 96.0, 0.0]]], dtype=jnp.float32),
        vel=jnp.zeros((1, 1, 3), dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_STAND]], dtype=jnp.int8),
        alive=jnp.ones((1, 1), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 1), dtype=jnp.bool_),
        on_ground=jnp.ones((1, 1), dtype=jnp.bool_),
    )
    jump_act = idle_move_action(1, 1)._replace(want_jump=jnp.ones((1, 1), dtype=jnp.bool_))
    idle_act = idle_move_action(1, 1)

    max_allowed_z = 80.0 - float(STANCE_HEIGHTS[0])
    cur = step_movement(agents, jump_act, tables, config, cell_size=cell)
    peak_z = float(cur.pos[0, 0, 2])
    assert peak_z <= max_allowed_z + 1e-4, f"Head clipped through 80u ceiling: z={peak_z:.3f}"
    # After bonking the ceiling on tick 1, upward velocity must be zeroed (<= 0).
    assert float(cur.vel[0, 0, 2]) <= 0.0

    for _ in range(15):
        cur = step_movement(cur, idle_act, tables, config, cell_size=cell)
        assert float(cur.pos[0, 0, 2]) <= max_allowed_z + 1e-4
    assert bool(cur.on_ground[0, 0])
    assert abs(float(cur.pos[0, 0, 2]) - 0.0) < 1e-3
    assert float(cur.health[0, 0]) == float(agents.health[0, 0])

    # Case 2: Crouched bot (49u) under a 55.7u overhang (floor=-66.7, ceiling=-11.0) with upward vz
    # bonks at ceiling - 49 = -60.0 and lands back on -66.7 without clipping or freezing mid-air.
    floor_z = -66.7
    overhang_free = 55.7
    ceiling_z = floor_z + overhang_free
    floor_low = np.full((1, nx, ny), np.float32(floor_z), dtype=np.float32)
    free_low = np.full((1, nx, ny), np.float32(overhang_free), dtype=np.float32)
    tables_low = _empty_tables(jnp.asarray(floor_low, dtype=jnp.float32), caps)._replace(
        hull_free=jnp.asarray(free_low, dtype=jnp.float32),
    )
    crouch_air = agents._replace(
        pos=jnp.asarray([[[96.0, 96.0, floor_z]]], dtype=jnp.float32),
        vel=jnp.asarray([[[0.0, 0.0, 268.0]]], dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8),
        on_ground=jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    crouch_idle = idle_move_action(1, 1)._replace(want_stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8))
    max_crouch_z = ceiling_z - float(STANCE_HEIGHTS[1])
    cur2 = crouch_air
    for _ in range(15):
        cur2 = step_movement(cur2, crouch_idle, tables_low, config, cell_size=cell)
        assert float(cur2.pos[0, 0, 2]) <= max_crouch_z + 1e-3, (
            f"Crouched bot clipped into overhang: z={float(cur2.pos[0, 0, 2]):.3f} > {max_crouch_z:.3f}"
        )
    assert bool(cur2.on_ground[0, 0])
    assert abs(float(cur2.pos[0, 0, 2]) - floor_z) < 1e-2
    assert float(cur2.vel[0, 0, 2]) == 0.0

    # Verify JIT parity and zero-while/cond/float64 invariants with hull_free enabled.
    jaxpr_text = str(jax.make_jaxpr(lambda a, m: step_movement(a, m, tables, config, cell_size=cell))(agents, jump_act))
    assert "while" not in jaxpr_text
    assert "cond" not in jaxpr_text
    assert "float64" not in jaxpr_text


def test_two_storey_ledge_ceiling_never_blocks_upper_storey_or_pulls_down() -> None:
    """Two-storey ledge: lower-storey ceiling never blocks upper-storey jumps/stand-up or pulls airborne bots down."""
    cell = CELL
    floor_grid = np.full((2, 24, 24), np.float32(np.nan), dtype=np.float32)
    free_grid = np.full((2, 24, 24), np.float32(np.nan), dtype=np.float32)
    # Layer 0 (lower storey): z=0 with ceiling at z=120 everywhere.
    floor_grid[0, :, :], free_grid[0, :, :] = 0.0, 120.0
    # Layer 1 (upper storey): z=144 for y_idx >= 12 (y >= 96), open headroom 200u, plus 56u overhang at x_idx >= 18.
    floor_grid[1, :, 12:], free_grid[1, :, 12:] = 144.0, 200.0
    free_grid[1, 18:, 12:] = 56.0

    caps = BucketCaps(areas=1, edges=1, agents=1)
    tables = _empty_tables(jnp.asarray(floor_grid, dtype=jnp.float32), caps)._replace(
        hull_free=jnp.asarray(free_grid, dtype=jnp.float32),
    )
    config = SimConfig(dt=0.05, max_move_substeps=2, caps=caps, enable_jump=True, enable_prone=True)
    base_agents = init_empty_state(jax.random.PRNGKey(23), 1, caps).agents._replace(
        vel=jnp.zeros((1, 1, 3), dtype=jnp.float32),
        alive=jnp.ones((1, 1), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 1), dtype=jnp.bool_),
        on_ground=jnp.ones((1, 1), dtype=jnp.bool_),
    )
    idle_act = idle_move_action(1, 1)
    stand_act = idle_act._replace(want_stance=jnp.asarray([[STANCE_STAND]], dtype=jnp.int8))
    crouch_idle = idle_act._replace(want_stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8))

    # 1. Standing bot near upper-storey ledge (y=112.5) reaches full jump apex without lower-storey interference.
    ledge_agents = base_agents._replace(
        pos=jnp.asarray([[[64.0, 112.5, 144.0]]], dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_STAND]], dtype=jnp.int8),
    )
    cur = step_movement(
        ledge_agents, idle_act._replace(want_jump=jnp.ones((1, 1), dtype=jnp.bool_)), tables, config, cell_size=cell
    )
    peak_z = float(cur.pos[0, 0, 2])
    for _ in range(15):
        cur = step_movement(cur, idle_act, tables, config, cell_size=cell)
        peak_z = max(peak_z, float(cur.pos[0, 0, 2]))
    assert peak_z >= 144.0 + 45.0, f"Upper-storey jump near ledge cut by lower storey: peak_z={peak_z:.2f}"
    assert bool(cur.on_ground[0, 0])
    assert abs(float(cur.pos[0, 0, 2]) - 144.0) < 1e-2

    # 2. Crouched bot at the same ledge position can stand up without being blocked by the lower storey.
    crouch_ledge = ledge_agents._replace(
        stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8),
        motor=base_agents.motor._replace(crouch_frac=jnp.ones((1, 1), dtype=jnp.float32)),
    )
    assert int(step_movement(crouch_ledge, stand_act, tables, config, cell_size=cell).stance[0, 0]) == STANCE_STAND

    # 3. Airborne bot near the ledge above lower storey's 120u ceiling drops only by normal gravity and rises freely;
    #    even when already above ceiling - body_h under the 56u overhang, the clamp never pulls downward.
    air_falling = base_agents._replace(
        pos=jnp.asarray([[[64.0, 112.5, 160.0]]], dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_STAND]], dtype=jnp.int8),
        on_ground=jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    drop_1tick = 160.0 - float(step_movement(air_falling, idle_act, tables, config, cell_size=cell).pos[0, 0, 2])
    assert 0.0 < drop_1tick < 2.0, f"Airborne bot snapped downward over ledge: drop_1tick={drop_1tick:.2f}"
    after_rise = step_movement(
        air_falling._replace(vel=jnp.asarray([[[0.0, 0.0, 120.0]]], dtype=jnp.float32)),
        idle_act,
        tables,
        config,
        cell_size=cell,
    )
    assert float(after_rise.pos[0, 0, 2]) > 160.0

    overhang_above = base_agents._replace(
        pos=jnp.asarray([[[168.0, 144.0, 155.0]]], dtype=jnp.float32),
        vel=jnp.asarray([[[0.0, 0.0, 120.0]]], dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8),
        on_ground=jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    after_above = step_movement(overhang_above, crouch_idle, tables, config, cell_size=cell)
    assert 153.0 <= float(after_above.pos[0, 0, 2]) <= 155.0 + 1e-4

    # 4. Real low overhang (56u) on upper storey still clamps crouched jumps and falls back prone->crouch.
    overhang_prone = base_agents._replace(
        pos=jnp.asarray([[[168.0, 144.0, 144.0]]], dtype=jnp.float32),
        stance=jnp.asarray([[STANCE_PRONE]], dtype=jnp.int8),
        motor=base_agents.motor._replace(prone_cooldown=jnp.zeros((1, 1), dtype=jnp.float32)),
    )
    assert int(step_movement(overhang_prone, stand_act, tables, config, cell_size=cell).stance[0, 0]) == STANCE_CROUCH

    overhang_crouch = overhang_prone._replace(
        stance=jnp.asarray([[STANCE_CROUCH]], dtype=jnp.int8),
        motor=base_agents.motor._replace(crouch_frac=jnp.ones((1, 1), dtype=jnp.float32)),
    )
    assert int(step_movement(overhang_crouch, stand_act, tables, config, cell_size=cell).stance[0, 0]) == STANCE_CROUCH

    cur_oh = overhang_crouch._replace(
        vel=jnp.asarray([[[0.0, 0.0, 268.0]]], dtype=jnp.float32),
        on_ground=jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    max_overhang_z = 144.0 + 56.0 - float(STANCE_HEIGHTS[1])
    for _ in range(15):
        cur_oh = step_movement(cur_oh, crouch_idle, tables, config, cell_size=cell)
        assert float(cur_oh.pos[0, 0, 2]) <= max_overhang_z + 1e-3
    assert bool(cur_oh.on_ground[0, 0])
    assert abs(float(cur_oh.pos[0, 0, 2]) - 144.0) < 1e-2


def test_simmesh_five_storey_building_retains_walked_ground_floor(tmp_path: Path) -> None:
    """Walkable ground-floor nav areas stay in the 4-layer hull grid beneath four upper storeys."""
    mesh = _box_collision_mesh(
        [
            (-128.0, -128.0, -16.0, 128.0, 128.0, 0.0),
            (-128.0, -128.0, 176.0, 128.0, 128.0, 192.0),
            (-128.0, -128.0, 368.0, 128.0, 128.0, 384.0),
            (-128.0, -128.0, 560.0, 128.0, 128.0, 576.0),
            (-128.0, -128.0, 752.0, 128.0, 128.0, 768.0),
        ]
    )
    map_name = "five_storey_walked"
    write_mesh(tmp_path / f"{map_name}.simmesh.npz", mesh)

    ground = _rect_area(1, (-64.0, -64.0, 64.0, 64.0), 0.0, "ground")
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=(0.0, 0.0, 0.0), nav_areas=(1,)),
        attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((-32.0, 0.0, 0.0),), nav_areas=(1,)),
        defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=((32.0, 0.0, 0.0),), nav_areas=(1,)),
    )
    sim_map = SimMap(
        map_name=map_name,
        attacking_team=TEAM_SECURITY,
        areas=(ground,),
        edges=(),
        visibility=visibility_matrix([1], {1: [1]}),
        stages=(stage,),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=4, sim_cache=tmp_path)
    assert spec.tables.hull_grid is not None
    assert spec.tables.hull_free is not None
    center = spec.tables.area_centers[0]
    ok, sup_z = _sample_grid_floor(
        spec.tables.hull_grid,
        center[:2][None, None, :],
        center[2:3][None, :],
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=spec.cell_size,
        body_radius=HULL_HALF_WIDTH,
        hull_free=spec.tables.hull_free,
    )
    assert bool(ok[0, 0])
    assert abs(float(sup_z[0, 0]) - 0.0) <= 1.0


def test_tiled_hull_field_matches_untiled_across_thin_seam_geometry() -> None:
    """Haloed tiled HullField matches untiled rasterization bit-for-bit across tile seams with thin ledges."""
    # Place thin 4-unit-wide ledges right along the x=64 and y=64 tile boundaries (tile_cells=8, CELL=8).
    mesh = _box_collision_mesh(
        [
            (0.0, 0.0, -16.0, 200.0, 200.0, 0.0),
            (61.5, 16.0, 0.0, 65.5, 180.0, 96.0),
            (16.0, 61.5, 0.0, 180.0, 65.5, 96.0),
            (125.0, 24.0, 0.0, 129.0, 176.0, 48.0),
        ]
    )
    box = np.asarray([0.0, 0.0, 200.0, 200.0], dtype=np.float64)
    z_span = (-64.0, 256.0)
    untiled = fields_from_hits([field_hits(mesh_triangles(mesh), box, z_span, CELL)])[0]
    tiled = _build_tiled_hull_field(mesh, box, z_span, cell=CELL, tile_cells=8)
    np.testing.assert_array_equal(tiled.origin, untiled.origin)
    np.testing.assert_array_equal(tiled.floors, untiled.floors)
    np.testing.assert_array_equal(tiled.free, untiled.free)


def test_non_standable_area_center_and_spawn_snap_to_nearest_standable_cell(tmp_path: Path) -> None:
    """Area centers and spawn slots obstructed by a pillar snap to the nearest standable cell so bots can move."""
    # Open floor [-160, 160]^2 with a 16x16 pillar directly over (0, 0) covering area 1's center and attacker spawn.
    mesh = _box_collision_mesh(
        [
            (-160.0, -160.0, -16.0, 160.0, 160.0, 0.0),
            (-8.0, -8.0, 0.0, 8.0, 8.0, 96.0),
        ]
    )
    map_name = "pillar_center_snap"
    write_mesh(tmp_path / f"{map_name}.simmesh.npz", mesh)

    area_obstructed = _rect_area(1, (-64.0, -64.0, 64.0, 64.0), 0.0, "center_pillar")
    area_open = _rect_area(2, (64.0, -64.0, 128.0, 64.0), 0.0, "east_open")
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=(96.0, 0.0, 0.0), nav_areas=(2,)),
        attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(1,)),
        defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=((96.0, 0.0, 0.0),), nav_areas=(2,)),
    )
    sim_map = SimMap(
        map_name=map_name,
        attacking_team=TEAM_SECURITY,
        areas=(area_obstructed, area_open),
        edges=(
            SimEdge(source=1, target=2, distance=96.0, seconds=1.0, kind="walk"),
            SimEdge(source=2, target=1, distance=96.0, seconds=1.0, kind="walk"),
        ),
        visibility=visibility_matrix([1, 2], {1: [1, 2], 2: [1, 2]}),
        stages=(stage,),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, sim_cache=tmp_path)
    assert spec.tables.hull_grid is not None
    assert spec.tables.hull_free is not None

    # Snapped area center 0 must be standable.
    ok_areas, _ = _sample_grid_floor(
        spec.tables.hull_grid,
        spec.tables.area_centers[:2, :2][None],
        spec.tables.area_centers[:2, 2][None],
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=spec.cell_size,
        body_radius=HULL_HALF_WIDTH,
        hull_free=spec.tables.hull_free,
    )
    assert bool(jnp.all(ok_areas))

    # Every agent spawned by sim_reset must start on a standable cell.
    state, _ = sim_reset(jax.random.PRNGKey(0), spec.tables, spec.config, batch_size=2, rules=spec.rules)
    ok_reset, _ = _sample_grid_floor(
        spec.tables.hull_grid,
        state.agents.pos[..., :2],
        state.agents.pos[..., 2],
        origin_xy=jnp.zeros((2, 2), dtype=jnp.float32),
        cell_size=spec.cell_size,
        body_radius=HULL_HALF_WIDTH,
        hull_free=spec.tables.hull_free,
    )
    assert bool(jnp.all(ok_reset))


def test_combat_reset_excludes_unstandable_areas_and_clamps_jitter_to_standable(tmp_path: Path) -> None:
    """L0 combat resets exclude unstandable nav areas and fall back to standable centers when jitter hits a wall."""
    from mapgen.sim.core.exams import make_l0_combat_env_from_map_spec  # noqa: PLC0415

    # Two open rooms at x in [-160, -64] and [64, 160], plus a solid-filled unreachable room at x in [320, 400].
    mesh = _box_collision_mesh(
        [
            (-160.0, -80.0, -16.0, 160.0, 80.0, 0.0),
            (300.0, -80.0, -16.0, 440.0, 80.0, 128.0),
        ]
    )
    map_name = "combat_standable_filter"
    write_mesh(tmp_path / f"{map_name}.simmesh.npz", mesh)

    a1 = _rect_area(1, (-140.0, -60.0, -80.0, 60.0), 0.0, "west_room")
    a2 = _rect_area(2, (80.0, -60.0, 140.0, 60.0), 0.0, "east_room")
    a3 = _rect_area(3, (340.0, -40.0, 400.0, 40.0), 0.0, "solid_blocked")
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=(110.0, 0.0, 0.0), nav_areas=(2,)),
        attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((-110.0, 0.0, 0.0),), nav_areas=(1,)),
        defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=((110.0, 0.0, 0.0),), nav_areas=(2,)),
    )
    sim_map = SimMap(
        map_name=map_name,
        attacking_team=TEAM_SECURITY,
        areas=(a1, a2, a3),
        edges=(
            SimEdge(source=1, target=2, distance=220.0, seconds=1.5, kind="walk"),
            SimEdge(source=2, target=1, distance=220.0, seconds=1.5, kind="walk"),
            SimEdge(source=2, target=3, distance=260.0, seconds=1.5, kind="walk"),
            SimEdge(source=3, target=2, distance=260.0, seconds=1.5, kind="walk"),
        ),
        visibility=visibility_matrix([1, 2, 3], {1: [1, 2, 3], 2: [1, 2, 3], 3: [1, 2, 3]}),
        stages=(stage,),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=4, sim_cache=tmp_path)
    assert spec.tables.hull_grid is not None
    assert spec.tables.hull_free is not None
    _env_spec, reset_fn, _step_fn = make_l0_combat_env_from_map_spec(
        spec,
        batch_size=32,
        enemy_spawn_jitter=48.0,
    )
    sim_st, _ = reset_fn(jax.random.PRNGKey(7), spec.tables)
    active = np.asarray(sim_st.agents.active_mask & sim_st.agents.alive, dtype=bool)
    areas = np.asarray(sim_st.agents.area_idx, dtype=np.int32)
    assert not bool(np.any(active & (areas == 2)))

    ok_combat, _ = _sample_grid_floor(
        spec.tables.hull_grid,
        sim_st.agents.pos[..., :2],
        sim_st.agents.pos[..., 2],
        origin_xy=jnp.zeros((32, 2), dtype=jnp.float32),
        cell_size=spec.cell_size,
        body_radius=HULL_HALF_WIDTH,
        hull_free=spec.tables.hull_free,
    )
    assert bool(np.all((~active) | np.asarray(ok_combat, dtype=bool)))


def test_tiled_hull_field_preserves_tall_solid_above_z_span() -> None:
    """Tiled HullField matches untiled rasterization when a solid wall extends above ``z_span[1]``."""
    # Ground slab at z=0 with a tall wall at x in [64, 96] rising to z=512 (well above z_span[1]=160).
    mesh = _box_collision_mesh(
        [
            (0.0, 0.0, -16.0, 200.0, 200.0, 0.0),
            (64.0, 0.0, -16.0, 96.0, 200.0, 512.0),
        ]
    )
    box = np.asarray([0.0, 0.0, 200.0, 200.0], dtype=np.float64)
    z_span = (-64.0, 160.0)
    untiled = fields_from_hits([field_hits(mesh_triangles(mesh), box, z_span, CELL)])[0]
    tiled = _build_tiled_hull_field(mesh, box, z_span, cell=CELL, tile_cells=8)
    np.testing.assert_array_equal(tiled.origin, untiled.origin)
    np.testing.assert_array_equal(tiled.floors, untiled.floors)
    np.testing.assert_array_equal(tiled.free, untiled.free)
    # Columns strictly inside the tall wall (x in [68, 92]) must have no finite floor at z=0.
    xs = tiled.origin[0] + np.arange(tiled.floors.shape[0]) * CELL
    wall_cols = (xs >= 68.0) & (xs <= 92.0)
    assert bool(np.any(wall_cols))
    assert not bool(np.any(np.isfinite(tiled.floors[wall_cols, 10, :])))


def test_snap_point_refuses_storey_drop_and_wall_crossing() -> None:
    """``_snap_point_to_standable_np`` never drops down a storey or snaps across a solid wall."""
    from mapgen.sim.core.map_bridge import _snap_point_to_standable_np  # noqa: PLC0415

    origin = np.zeros(2, dtype=np.float32)

    # 1. Storey drop guard: upper storey at z=128 is non-standable everywhere; lower storey at z=0 is open.
    fg_two = np.full((2, 32, 32), np.nan, dtype=np.float32)
    fr_two = np.full((2, 32, 32), np.nan, dtype=np.float32)
    fg_two[0, :, :] = 0.0
    fr_two[0, :, :] = 120.0
    fg_two[1, :, :] = 128.0
    fr_two[1, :, :] = 32.0  # too low for standing hull
    found_drop, _, _, _ = _snap_point_to_standable_np(
        128.0,
        128.0,
        128.0,
        floor_grid=fg_two,
        free_grid=fr_two,
        origin_xy=origin,
        origin_shift=origin,
        cell_size=CELL,
    )
    assert not found_drop

    # 2. Wall-crossing guard: Room A (x in [0, 14]) separated by a solid wall (x=15..16) from Room B (x in [17, 31]).
    fg_wall = np.full((1, 32, 32), np.nan, dtype=np.float32)
    fr_wall = np.full((1, 32, 32), np.nan, dtype=np.float32)
    fg_wall[0, :, :] = 0.0
    fr_wall[0, :, :] = 200.0
    fg_wall[0, 15:17, :] = np.nan
    fr_wall[0, 15:17, :] = np.nan
    found_same_room, sx, _sy, sz = _snap_point_to_standable_np(
        (14 + 0.5) * CELL,
        (16 + 0.5) * CELL,
        0.0,
        floor_grid=fg_wall,
        free_grid=fr_wall,
        origin_xy=origin,
        origin_shift=origin,
        cell_size=CELL,
    )
    assert found_same_room
    assert sx < 15.0 * CELL
    assert abs(sz - 0.0) <= 1.0

    # 3. Point buried >= 2 cells deep inside a solid wall block must not snap out the far side.
    fg_thick = np.full((1, 32, 32), 0.0, dtype=np.float32)
    fr_thick = np.full((1, 32, 32), 200.0, dtype=np.float32)
    fg_thick[0, 10:20, :] = 1024.0  # roof over solid block, no floor near z=0
    found_buried, _, _, _ = _snap_point_to_standable_np(
        (15 + 0.5) * CELL,
        (16 + 0.5) * CELL,
        0.0,
        floor_grid=fg_thick,
        free_grid=fr_thick,
        origin_xy=origin,
        origin_shift=origin,
        cell_size=CELL,
    )
    assert not found_buried


def test_hullfield_link_filtering_excludes_wall_blocked_non_ladder_links_and_keeps_ladders() -> None:
    """Build-time HullField filtering drops wall-blocked walk links, keeps ladders, and makes walk_next passable."""
    from mapgen.sim.core.map_bridge import EDGE_FLAG_LADDER, map_spec_from_world  # noqa: PLC0415
    from mapgen.sim.hullfield import STANCE_HEIGHTS, STRIDE, link_passable  # noqa: PLC0415

    nx, ny = 48, 32  # 384 x 256 world units at CELL=8
    floors = np.full((nx, ny, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((nx, ny, LAYERS), dtype=np.float32)
    floors[:, :, 0] = 0.0
    free[:, :, 0] = 200.0
    # Solid wall separating area 0 (x=48, y=48) from area 3 (x=208, y=48), leaving detour y >= 144 open.
    floors[14:18, :18, :] = -np.inf
    free[14:18, :18, :] = 0.0
    # Upper platform for ladder destination area 4 at (x=304, y=48, z=128).
    floors[34:44, 2:12, 1] = 128.0
    free[34:44, 2:12, 1] = 200.0

    hull = HullField(origin=np.zeros((2,), dtype=np.float32), floors=floors, free=free, sight=None)

    areas = (
        _rect_area(1, (24.0, 24.0, 72.0, 72.0), 0.0, "start"),
        _rect_area(2, (24.0, 168.0, 72.0, 216.0), 0.0, "detour_a"),
        _rect_area(3, (184.0, 168.0, 232.0, 216.0), 0.0, "detour_b"),
        _rect_area(4, (184.0, 24.0, 232.0, 72.0), 0.0, "goal"),
        _rect_area(5, (280.0, 24.0, 328.0, 72.0), 128.0, "upper_ladder"),
    )
    edges = (
        # Direct walk link across the solid wall — must be filtered out by HullField link_passable.
        SimEdge(source=1, target=4, distance=160.0, seconds=0.8, kind="walk"),
        SimEdge(source=4, target=1, distance=160.0, seconds=0.8, kind="walk"),
        # Open detour around the wall.
        SimEdge(source=1, target=2, distance=144.0, seconds=0.7, kind="walk"),
        SimEdge(source=2, target=1, distance=144.0, seconds=0.7, kind="walk"),
        SimEdge(source=2, target=3, distance=160.0, seconds=0.8, kind="walk"),
        SimEdge(source=3, target=2, distance=160.0, seconds=0.8, kind="walk"),
        SimEdge(source=3, target=4, distance=144.0, seconds=0.7, kind="walk"),
        SimEdge(source=4, target=3, distance=144.0, seconds=0.7, kind="walk"),
        # Ladder link up to upper platform — must remain intact even though a standing walk cannot climb 128u.
        SimEdge(source=4, target=5, distance=160.0, seconds=1.2, kind="ladder"),
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_hull_link_filter",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=areas[3].center, nav_areas=(4,)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(1,)),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=(areas[3].center,), nav_areas=(4,)
                ),
            ),
        ),
    )

    spec = map_spec_from_world(sim_map, hull_field=hull, num_agents=2, num_rays=0, shift_to_origin=True)
    wn = np.asarray(spec.tables.walk_next)
    wd = np.asarray(spec.tables.walk_dist)
    # Direct wall-blocked shortcut (0 -> 3) must be dropped; route must detour 0 -> 1 -> 2 -> 3.
    assert int(wn[0, 3]) == 1
    assert int(wn[1, 3]) == 2
    assert int(wn[2, 3]) == 3
    assert np.isfinite(float(wd[0, 3]))
    # Ladder link (3 -> 4) must remain usable.
    assert int(wn[3, 4]) == 4
    assert np.isfinite(float(wd[0, 4]))

    # Regression check: no step of walk_next uses any non-ladder link rejected by hullfield.link_passable.
    num_areas = spec.valid_area_count
    num_edges = spec.valid_edge_count
    centers = np.asarray(spec.tables.area_centers[:num_areas], dtype=np.float32)
    e_src = np.asarray(spec.tables.edge_src[:num_edges], dtype=np.int32)
    e_dst = np.asarray(spec.tables.edge_dst[:num_edges], dtype=np.int32)
    e_flags = np.asarray(spec.tables.edge_flags[:num_edges], dtype=np.int16)
    ladder_pairs = {
        (int(s), int(d))
        for s, d, f in zip(e_src.tolist(), e_dst.tolist(), e_flags.tolist(), strict=True)
        if (f & EDGE_FLAG_LADDER) != 0
    }
    fg = np.asarray(spec.tables.hull_grid, dtype=np.float32)
    fr = np.asarray(spec.tables.hull_free, dtype=np.float32)
    hf_floors = np.where(np.isfinite(fg), fg, np.float32(-np.inf)).transpose(1, 2, 0)
    hf_free = np.where(np.isfinite(fr), fr, np.float32(0.0)).transpose(1, 2, 0)
    hf_origin = np.asarray([0.5 * CELL, 0.5 * CELL], dtype=np.float32)
    grid = (jnp.asarray(hf_floors), jnp.asarray(hf_free), jnp.asarray(hf_origin))

    checked_hops: set[tuple[int, int]] = set()
    for src in range(num_areas):
        for dst in range(num_areas):
            nxt = int(wn[src, dst])
            if nxt < 0 or nxt == src or (src, nxt) in ladder_pairs or (src, nxt) in checked_hops:
                continue
            checked_hops.add((src, nxt))
            start = centers[src]
            end = centers[nxt]
            dist_xy = float(np.linalg.norm(end[:2] - start[:2]))
            strides = max(2, 4 * int(np.ceil(dist_xy / float(STRIDE))) + 2)
            assert bool(
                link_passable(
                    grid,
                    jnp.asarray(start, dtype=jnp.float32),
                    jnp.asarray(end, dtype=jnp.float32),
                    jnp.float32(STANCE_HEIGHTS[0]),
                    strides,
                )
            ), f"walk_next hop {(src, nxt)} rejected by hullfield.link_passable"
