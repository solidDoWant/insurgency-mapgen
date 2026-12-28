"""Tests for multi-floor hull grid layers and open nav-link floor bridging in core."""

from __future__ import annotations

import ast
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
    _stamp_nav_areas_and_links_onto_hull,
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
    HullField,
    field_hits,
    fields_from_hits,
    mesh_triangles,
)
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix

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

    # 1. Upper-floor bot at (x=48, y=160, z=144) walking south toward wall over doorway (y=128) stops at >= 140.
    y_upper, z_upper = _walk_south((48.0, 160.0, 144.0))
    assert y_upper >= 140.0, f"Upper-floor bot clipped through wall over doorway to y={y_upper:.1f}"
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


def test_stamp_nav_areas_onto_hull_opens_narrow_passages_and_preserves_ceilings() -> None:
    """Stamping nav areas onto a HullField opens narrow obstacles while preserving real ceilings."""
    cell = CELL
    nx, ny = 32, 32
    floor_grid = np.full((MAX_FLOOR_LAYERS, nx, ny), np.float32(np.nan), dtype=np.float32)
    free_grid = np.full((MAX_FLOOR_LAYERS, nx, ny), np.float32(np.nan), dtype=np.float32)

    # Lower storey at z=0 with real ceiling height 110 (upper wall above z=110).
    floor_grid[0, :, :] = 0.0
    free_grid[0, :, :] = 110.0
    # Upper storey floor at z=144 only for y_idx >= 16 (y >= 128).
    floor_grid[1, :, 16:] = 144.0
    free_grid[1, :, 16:] = 200.0
    # Punch a single-cell obstacle hole at (10, 8) (world ~80, 64) on the lower storey.
    floor_grid[0, 10, 8] = np.float32(np.nan)
    free_grid[0, 10, 8] = np.float32(np.nan)

    lower_a = _rect_area(1, (48.0, 48.0, 112.0, 112.0), 0.0, "lower_a")
    lower_b = _rect_area(2, (128.0, 48.0, 192.0, 112.0), 0.0, "lower_b")
    upper_a = _rect_area(3, (48.0, 144.0, 192.0, 224.0), 144.0, "upper_a")
    edges = (SimEdge(source=1, target=2, distance=80.0, seconds=0.5, kind="walk"),)

    _stamp_nav_areas_and_links_onto_hull(
        floor_grid,
        free_grid,
        (lower_a, lower_b, upper_a),
        edges,
        frozenset(),
        min_x=0.0,
        min_y=0.0,
        cell_size=cell,
    )

    # 1. Lower nav area center (80, 64, 0) is now walkable despite the single-cell mesh hole.
    ok_low, _ = _sample_grid_floor(
        jnp.asarray(floor_grid),
        jnp.asarray([[[80.0, 64.0]]], dtype=jnp.float32),
        jnp.asarray([[0.0]], dtype=jnp.float32),
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=cell,
        body_radius=HULL_HALF_WIDTH,
        hull_free=jnp.asarray(free_grid),
    )
    assert bool(ok_low[0, 0])

    # 2. Lower storey ceiling under the upper-floor wall (y=112, z=0) stays capped at <= 110,
    #    so an upper-floor standing bot at (80, 112, 144) is still blocked by the wall.
    ok_upper_over_wall, _ = _sample_grid_floor(
        jnp.asarray(floor_grid),
        jnp.asarray([[[80.0, 112.0]]], dtype=jnp.float32),
        jnp.asarray([[144.0]], dtype=jnp.float32),
        origin_xy=jnp.zeros((1, 2), dtype=jnp.float32),
        cell_size=cell,
        body_radius=HULL_HALF_WIDTH,
        hull_free=jnp.asarray(free_grid),
    )
    assert not bool(ok_upper_over_wall[0, 0])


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
