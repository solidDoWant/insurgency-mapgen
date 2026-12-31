"""Parity tests for fused Pallas-Triton movement kernels vs XLA reference."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid
from mapgen.sim.core.movement import MoveAction, idle_move_action, step_movement
from mapgen.sim.core.movement_pallas import (
    PALLAS_BLOCK_SIZE,
    lean_wall_blocked_pallas,
    sample_headroom_pallas,
    update_area_indices_pallas,
    wall_slide_step_pallas,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_STAND,
    AgentState,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH
from mapgen.sim.stamina import stamina_max


def _build_arena_grids() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build 2-storey floor/free grids and nav area centers for multi-floor parity tests."""
    grid_w, grid_h = 48, 48
    floor = np.full((2, grid_w, grid_h), np.nan, dtype=np.float32)
    free = np.full((2, grid_w, grid_h), np.nan, dtype=np.float32)

    floor[0, 2:46, 2:46] = 0.0
    free[0, 2:46, 2:46] = 120.0
    floor[0, 12:18, 4:20] = 12.0  # step-up platform (<= STEP_HEIGHT)
    free[0, 12:18, 4:20] = 108.0
    floor[0, 18:24, 4:20] = 40.0  # high ledge (> STEP_HEIGHT)
    free[0, 18:24, 4:20] = 100.0
    floor[0, 28:30, 10:35] = np.nan  # vertical wall for Y wall-slide & lean block
    free[0, 28:30, 10:35] = np.nan
    floor[0, 6:28, 34:36] = np.nan  # horizontal wall for X wall-slide
    free[0, 6:28, 34:36] = np.nan
    free[0, 4:12, 22:32] = 60.0  # low crouch-only ceiling
    floor[1, 4:26, 4:26] = 140.0  # second storey
    free[1, 4:26, 4:26] = 100.0

    area_cap = 64
    centers = np.zeros((area_cap, 3), dtype=np.float32)
    idx = 0
    for gx in range(4, 44, 8):
        for gy in range(4, 44, 8):
            if idx < 25:
                centers[idx] = [gx * CELL, gy * CELL, 0.0]
                idx += 1
    for gx in range(6, 24, 8):
        for gy in range(6, 24, 8):
            if idx < 34:
                centers[idx] = [gx * CELL, gy * CELL, 140.0]
                idx += 1
    return floor, free, centers, idx


def _build_multifloor_tables(*, batched_batch: int | None = None) -> SimStaticTables:
    """Build a 2-storey multi-floor test arena with doors, breakables, and area_grid."""
    floor, free, centers, num_areas = _build_arena_grids()
    area_cap = int(centers.shape[0])
    area_grid_np, area_meta_np = build_area_spatial_grid(centers, num_areas)

    door_bounds_np = np.asarray(
        [
            [10.0 * CELL, 10.0 * CELL, 0.0, 11.5 * CELL, 14.0 * CELL, 80.0],
            [34.0 * CELL, 10.0 * CELL, 0.0, 35.5 * CELL, 14.0 * CELL, 80.0],
        ],
        dtype=np.float32,
    )
    brk_bounds_np = np.asarray(
        [
            [10.0 * CELL, 20.0 * CELL, 0.0, 11.5 * CELL, 24.0 * CELL, 80.0],
            [34.0 * CELL, 20.0 * CELL, 0.0, 35.5 * CELL, 24.0 * CELL, 80.0],
        ],
        dtype=np.float32,
    )
    valid_2 = np.ones((2,), dtype=bool)
    kind_2 = np.zeros((2,), dtype=np.int8)

    def _maybe_batch(arr: np.ndarray, dtype: Any) -> jax.Array:
        j = jnp.asarray(arr, dtype=dtype)
        return j if batched_batch is None else jnp.broadcast_to(j[None, ...], (batched_batch, *j.shape))

    num_areas_arr = jnp.int32(num_areas) if batched_batch is None else jnp.full((batched_batch,), num_areas, jnp.int32)
    return SimStaticTables(
        area_centers=_maybe_batch(centers, jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((16,), dtype=jnp.int32),
        edge_dst=jnp.zeros((16,), dtype=jnp.int32),
        edge_flags=jnp.zeros((16,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=num_areas_arr,
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(2),
        num_breakables=jnp.int32(2),
        hull_grid=_maybe_batch(floor, jnp.float32),
        hull_free=_maybe_batch(free, jnp.float32),
        door_bounds=_maybe_batch(door_bounds_np, jnp.float32),
        door_valid=_maybe_batch(valid_2, jnp.bool_),
        breakable_bounds=_maybe_batch(brk_bounds_np, jnp.float32),
        breakable_valid=_maybe_batch(valid_2, jnp.bool_),
        breakable_kind=_maybe_batch(kind_2, jnp.int8),
        area_grid=_maybe_batch(area_grid_np, jnp.int32),
        area_grid_meta=_maybe_batch(area_meta_np, jnp.float32),
    )


def _assert_agents_parity(got: AgentState, ref: AgentState) -> None:
    """Assert bit-close float parity and exact integer/bool parity between Pallas and XLA outputs."""
    np.testing.assert_allclose(np.asarray(got.pos), np.asarray(ref.pos), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.vel), np.asarray(ref.vel), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.yaw), np.asarray(ref.yaw), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.pitch), np.asarray(ref.pitch), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.health), np.asarray(ref.health), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.motor.lean), np.asarray(ref.motor.lean), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.motor.eye_height), np.asarray(ref.motor.eye_height), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(got.motor.fall_start_z),
        np.asarray(ref.motor.fall_start_z),
        atol=1e-5,
        rtol=1e-5,
        equal_nan=True,
    )
    np.testing.assert_array_equal(np.asarray(got.area_idx), np.asarray(ref.area_idx))
    np.testing.assert_array_equal(np.asarray(got.on_ground), np.asarray(ref.on_ground))
    np.testing.assert_array_equal(np.asarray(got.alive), np.asarray(ref.alive))
    np.testing.assert_array_equal(np.asarray(got.stance), np.asarray(ref.stance))
    np.testing.assert_array_equal(np.asarray(got.motor.airborne_jump), np.asarray(ref.motor.airborne_jump))
    for leaf in jax.tree_util.tree_leaves(got):
        if hasattr(leaf, "dtype"):
            assert leaf.dtype != jnp.float64


def _build_comprehensive_agents_and_action(batch: int, num_agents: int) -> tuple[AgentState, MoveAction]:
    """Build 10-agent scenario exercising wall-slide, step-up, multi-floor, doors, breakables, dead, OOB."""
    caps = BucketCaps(agents=num_agents, doors=2, breakables=2)
    state = init_empty_state(jax.random.PRNGKey(42), batch, caps)
    pos = np.zeros((batch, num_agents, 3), dtype=np.float32)
    vel = np.zeros((batch, num_agents, 3), dtype=np.float32)
    yaw = np.zeros((batch, num_agents), dtype=np.float32)
    stance = np.full((batch, num_agents), STANCE_STAND, dtype=np.int8)
    alive = np.ones((batch, num_agents), dtype=bool)
    active = np.ones((batch, num_agents), dtype=bool)
    og = np.ones((batch, num_agents), dtype=bool)
    area = np.zeros((batch, num_agents), dtype=np.int32)
    move = np.zeros((batch, num_agents, 2), dtype=np.float32)
    want_stance = np.full((batch, num_agents), STANCE_STAND, dtype=np.int8)
    want_jump = np.zeros((batch, num_agents), dtype=bool)
    want_lean = np.zeros((batch, num_agents), dtype=np.int8)

    for b in range(batch):
        j = float(b) * 1.5
        pos[b, 0], move[b, 0], yaw[b, 0], want_lean[b, 0] = (
            [28.0 * CELL - HULL_HALF_WIDTH - 2.0, 18.0 * CELL + j, 0.0],
            [0.7, 0.7],
            45.0,
            -1,
        )
        pos[b, 1], move[b, 1], yaw[b, 1] = [14.0 * CELL + j, 34.0 * CELL - HULL_HALF_WIDTH - 2.0, 0.0], [0.7, 0.7], 45.0
        pos[b, 2], move[b, 2] = [12.0 * CELL - HULL_HALF_WIDTH - 2.0, 8.0 * CELL + j, 0.0], [1.0, 0.0]
        pos[b, 3], move[b, 3] = [18.0 * CELL - HULL_HALF_WIDTH - 2.0, 8.0 * CELL + j, 12.0], [1.0, 0.0]
        pos[b, 4], vel[b, 4], move[b, 4], want_jump[b, 4] = (
            [14.0 * CELL + j, 14.0 * CELL, 140.0],
            [120.0, 0.0, 0.0],
            [1.0, 0.0],
            True,
        )
        pos[b, 5], stance[b, 5], want_stance[b, 5], move[b, 5] = (
            [8.0 * CELL, 26.0 * CELL, 0.0],
            STANCE_CROUCH,
            STANCE_STAND,
            [0.5, 0.2],
        )
        pos[b, 6], move[b, 6] = [10.0 * CELL - HULL_HALF_WIDTH - 2.0, 12.0 * CELL, 0.0], [1.0, 0.0]
        pos[b, 7], move[b, 7] = [10.0 * CELL - HULL_HALF_WIDTH - 2.0, 22.0 * CELL, 0.0], [1.0, 0.0]
        pos[b, 8], alive[b, 8], move[b, 8], area[b, 8] = [27.0 * CELL, 18.0 * CELL, 0.0], False, [1.0, 0.0], 5
        pos[b, 9], alive[b, 9], active[b, 9], og[b, 9], area[b, 9] = (
            [-500.0, 5000.0, 0.0],
            False,
            False,
            False,
            NO_INDEX,
        )

    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        vel=jnp.asarray(vel),
        yaw=jnp.asarray(yaw),
        stance=jnp.asarray(stance),
        alive=jnp.asarray(alive),
        active_mask=jnp.asarray(active),
        on_ground=jnp.asarray(og),
        area_idx=jnp.asarray(area),
        stamina=jnp.full((batch, num_agents), float(stamina_max(60.0)), dtype=jnp.float32),
    )
    action = idle_move_action(batch, num_agents)._replace(
        move_xy=jnp.asarray(move),
        want_stance=jnp.asarray(want_stance),
        want_jump=jnp.asarray(want_jump),
        want_lean=jnp.asarray(want_lean),
    )
    return agents, action


@pytest.mark.parametrize("shape", [(1, 10), (7, 10)])
@pytest.mark.parametrize("batched_tables", [False, True])
def test_step_movement_pallas_interpret_parity_comprehensive(
    shape: tuple[int, int],
    batched_tables: bool,
) -> None:
    """Verify full step_movement parity across multi-floor, wall-slide, doors, breakables, lean, dead, and OOB."""
    batch, num_agents = shape
    assert (batch * num_agents) % PALLAS_BLOCK_SIZE != 0
    caps = BucketCaps(agents=num_agents, doors=2, breakables=2)
    config = SimConfig(caps=caps, max_move_substeps=2)
    state = init_empty_state(jax.random.PRNGKey(42), batch, caps)
    tables = _build_multifloor_tables(batched_batch=batch if batched_tables else None)
    agents, action = _build_comprehensive_agents_and_action(batch, num_agents)

    world = state.world._replace(
        door_open=jnp.broadcast_to(jnp.asarray([False, True], dtype=jnp.bool_)[None, :], (batch, 2)),
        breakable_hp=jnp.broadcast_to(jnp.asarray([50.0, 0.0], dtype=jnp.float32)[None, :], (batch, 2)),
    )
    step_xla = jax.jit(lambda ag, act, w: step_movement(ag, act, tables, config, world=w, use_pallas=False))
    step_pallas = jax.jit(
        lambda ag, act, w: step_movement(ag, act, tables, config, world=w, use_pallas=True, pallas_interpret=True)
    )

    cur_xla, cur_pallas = agents, agents
    no_jump = jnp.zeros((batch, num_agents), dtype=jnp.bool_)
    for tick in range(6):
        tick_action = action if tick == 0 else action._replace(want_jump=no_jump)
        cur_xla = step_xla(cur_xla, tick_action, world)
        cur_pallas = step_pallas(cur_pallas, tick_action, world)
        _assert_agents_parity(cur_pallas, cur_xla)

    assert float(cur_pallas.pos[0, 0, 0]) <= 28.5 * CELL - HULL_HALF_WIDTH + 1e-3
    assert float(cur_pallas.pos[0, 0, 1]) > 18.0 * CELL + 5.0
    assert float(cur_pallas.pos[0, 1, 1]) <= 34.5 * CELL - HULL_HALF_WIDTH + 1e-3
    assert float(cur_pallas.pos[0, 1, 0]) > 14.0 * CELL + 5.0
    assert float(cur_pallas.pos[0, 2, 2]) == pytest.approx(12.0, abs=1e-3)
    assert int(cur_pallas.stance[0, 5]) == STANCE_CROUCH
    assert float(cur_pallas.pos[0, 6, 0]) <= 10.0 * CELL - HULL_HALF_WIDTH + 1e-3
    assert float(cur_pallas.pos[0, 7, 0]) <= 10.0 * CELL - HULL_HALF_WIDTH + 1e-3
    assert float(cur_pallas.pos[0, 8, 0]) == pytest.approx(27.0 * CELL, abs=1e-5)
    assert int(cur_pallas.area_idx[0, 8]) == 5
    assert int(cur_pallas.area_idx[0, 9]) == NO_INDEX


def test_pallas_kernels_direct_edge_cases() -> None:
    """Test individual Pallas kernels on zero-lean, out-of-bounds, and dead-agent edge cases."""
    tables = _build_multifloor_tables()
    origin = jnp.zeros((2, 2), dtype=jnp.float32)
    pos = jnp.asarray(
        [
            [[6.0 * CELL, 6.0 * CELL, 0.0], [8.0 * CELL, 26.0 * CELL, 0.0], [-100.0, -100.0, 0.0]],
            [[8.0 * CELL, 26.0 * CELL, 0.0], [10.0 * CELL, 10.0 * CELL, 140.0], [6.0 * CELL, 6.0 * CELL, 0.0]],
        ],
        dtype=jnp.float32,
    )
    on_ground = jnp.ones((2, 3), dtype=jnp.bool_)
    live = jnp.asarray([[True, True, True], [False, True, True]], dtype=jnp.bool_)
    assert tables.hull_grid is not None
    assert tables.hull_free is not None

    head = sample_headroom_pallas(
        tables.hull_grid,
        tables.hull_free,
        pos,
        on_ground,
        live,
        origin_xy=origin,
        cell_size=CELL,
        body_radius=HULL_HALF_WIDTH,
        interpret=True,
    )
    assert float(head[0, 0]) == pytest.approx(120.0, abs=1e-4)
    assert float(head[0, 1]) == pytest.approx(60.0, abs=1e-4)
    assert np.isinf(float(head[0, 2]))
    assert np.isinf(float(head[1, 0]))
    assert float(head[1, 1]) == pytest.approx(100.0, abs=1e-4)

    blk_idle = lean_wall_blocked_pallas(
        tables.hull_grid,
        tables.hull_free,
        pos,
        jnp.zeros((2, 3), dtype=jnp.float32),
        eye_height=jnp.full((2, 3), 64.0, dtype=jnp.float32),
        req_lean=jnp.zeros((2, 3), dtype=jnp.float32),
        next_stance=jnp.full((2, 3), STANCE_STAND, dtype=jnp.int8),
        origin_xy=origin,
        cell_size=CELL,
        interpret=True,
    )
    assert not bool(jnp.any(blk_idle))

    xy = pos[..., :2]
    out_xy, out_z = wall_slide_step_pallas(
        xy,
        jnp.full((2, 3, 2), 6.0, dtype=jnp.float32),
        pos[..., 2],
        on_ground,
        tables,
        active_mask=live,
        origin_xy=origin,
        cell_size=CELL,
        body_radius=HULL_HALF_WIDTH,
        interpret=True,
    )
    np.testing.assert_allclose(np.asarray(out_xy[1, 0]), np.asarray(xy[1, 0]), atol=1e-6)
    assert float(out_z[1, 0]) == pytest.approx(float(pos[1, 0, 2]), abs=1e-6)
    np.testing.assert_allclose(np.asarray(out_xy[0, 2]), np.asarray(xy[0, 2]), atol=1e-6)

    cur_area = jnp.asarray([[0, 0, 3], [7, 0, 0]], dtype=jnp.int32)
    next_area = update_area_indices_pallas(pos, cur_area, live, tables, interpret=True)
    assert int(next_area[1, 0]) == 7
    assert int(next_area[1, 1]) >= 25
    assert int(next_area[0, 0]) < 25


def test_pallas_fall_damage_ceiling_bonk_and_open_obstacles_parity() -> None:
    """Verify exact parity on high fall damage, airborne ceiling bonk, and passable open doors/broken breakables."""
    batch, num_agents = 2, 4
    caps = BucketCaps(agents=num_agents, doors=2, breakables=2)
    config = SimConfig(caps=caps, max_move_substeps=2)
    state = init_empty_state(jax.random.PRNGKey(7), batch, caps)
    tables = _build_multifloor_tables()

    pos_np = np.asarray(
        [
            [
                [38.0 * CELL, 38.0 * CELL, 5.0],
                [6.0 * CELL, 6.0 * CELL, 40.0],
                [34.0 * CELL - HULL_HALF_WIDTH - 1.0, 12.0 * CELL, 0.0],
                [34.0 * CELL - HULL_HALF_WIDTH - 1.0, 22.0 * CELL, 0.0],
            ]
        ]
        * batch,
        dtype=np.float32,
    )
    vel_np = np.asarray(
        [[[0.0, 0.0, -700.0], [0.0, 0.0, 400.0], [200.0, 0.0, 0.0], [200.0, 0.0, 0.0]]] * batch,
        dtype=np.float32,
    )
    agents = state.agents._replace(
        pos=jnp.asarray(pos_np),
        vel=jnp.asarray(vel_np),
        alive=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        on_ground=jnp.asarray([[False, False, True, True]] * batch, dtype=jnp.bool_),
        stamina=jnp.full((batch, num_agents), float(stamina_max(60.0)), dtype=jnp.float32),
    )
    world = state.world._replace(
        door_open=jnp.broadcast_to(jnp.asarray([False, True], dtype=jnp.bool_)[None, :], (batch, 2)),
        breakable_hp=jnp.broadcast_to(jnp.asarray([50.0, 0.0], dtype=jnp.float32)[None, :], (batch, 2)),
    )
    move_vec = jnp.asarray([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
    action = idle_move_action(batch, num_agents)._replace(
        move_xy=jnp.broadcast_to(move_vec[None, ...], (batch, num_agents, 2)),
    )

    got = step_movement(agents, action, tables, config, world=world, use_pallas=True, pallas_interpret=True)
    ref = step_movement(agents, action, tables, config, world=world, use_pallas=False)
    _assert_agents_parity(got, ref)
    assert bool(got.on_ground[0, 0])
    assert float(got.health[0, 0]) < 100.0
    assert float(got.vel[0, 1, 2]) <= 0.0
    assert float(got.pos[0, 2, 0]) > 34.0 * CELL - HULL_HALF_WIDTH
    assert float(got.pos[0, 3, 0]) > 34.0 * CELL - HULL_HALF_WIDTH
